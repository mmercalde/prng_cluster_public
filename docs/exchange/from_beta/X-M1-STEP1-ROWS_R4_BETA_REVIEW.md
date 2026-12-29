# X-M1-STEP1-ROWS · R4 · Beta pre-commit review · 2026-12-29

## Prior record

I repeated the searches for glob, the two selectors and refusal wording in the programs and tests. I checked R3, the random-screen closing note, the owner log, AGENTS.md:228–234, CLAUDE.md:68–103, DEFERRED, TODO, BACKLOG, Beta rulings, proposals, chapter audits and related docs for B166, B186, failed existence checks, same-second fallback and suppressed JSON errors. I read s992a's report at the local path ending in `m1_rows_r4_read_s992a_s992a/ATTACK_s992a.md`. I did not search other hosts, private remotes, live studies or run state.

- **ALREADY RECORDED** — R3 findings 2–4, `docs/exchange/DEFERRED.md:90` and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8715,8721–8727,8747,8751`. See finding 1 for the omitted test instruction.
- **NEW** — A suppressed parser exception replaces the serial diagnosis. A failed partition fallback check can return a skipped study.
- **CHANGES A RULING** — None.

## Material reviewed

Base and supplied R4 HEAD `fb421201300837ca6b7dea4270adbf9e23c8307a`. Main `80fb74af36f5d1eadfc447ac79b777e1ce15338f` differs only in exchange documents. I reviewed the R4 delta and exact test amendment. Applying the package to the base produced tree `d8cdeca2521edf01d4c38f1f96c8bcb973004dce`. Applying both amendments to the reconstructed R3 form produced the same package diff.

| SHA-256 | Material |
|---|---|
| `f795d372d7fb7fd5b69da4818de159381a2d1b27c57e80015c011b0da32988dc` | R4 request |
| `687041e66c77a32e68f80493a0db5cdea82bcf351ef80587c7a2591c81f5f233` | Both package copies, supplied staged and working diffs, isolated diff |
| `e6befcf8e8f030ea300f4d89e03702c70db5a115f3e1ef90f2b1981ec3d7a102` | Delta since R3 excluding the discovery test |
| `8aafe2a87905138536afff71c811d290565f987b954d1867fecee82d72d730f9` | `test_only.diff`, byte-identical to the full-index test diff |

`git status --porcelain` at read, main then supplied R4 clone

```text
?? docs/exchange/to_beta/X-M1-STEP1-ROWS_R4_ALPHA_REVIEW_REQUEST_folder_read_once_cause_named.md

M  tests/test_discovery_boundary.py
A  tests/test_s935a_row_number_sessions.py
A  tests/test_s947a_row_identity.py
A  tests/test_s956a_session_refusal_order.py
M  tests/test_sequence_alignment_s909a.py
M  tests/test_step1_b123_published_trial_config.py
M  tests/test_step1_bayes_storage_path.py
M  tests/test_step1_random_screen.py
M  utils/sequence_alignment.py
M  utils/step1_sampler.py
M  window_optimizer.py
M  window_optimizer_bayesian.py
M  window_optimizer_integration_final.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Can a failed read still redirect selection, apart from R3 Q3? | OBJECTION | THEORETICAL — A failed fallback stat returned an excluded study on the unused multi-worker path. |
| Q2 · Does each refusal report the actual failure? | OBJECTION | LIVE — Serial automatic resume reported `StopIteration: 8` for a truncated trial distribution that raised a JSON decoding error. |
| Q3 · Exact registration and unchanged protection | NO OBJECTION | — |

**Only Q2 holds the package in my review.** The R3 second scan and misleading commit message are fixed. The remaining serial defect concerns the reason given to the operator. The study stayed intact.

Below B is `window_optimizer_bayesian.py`, I is `window_optimizer_integration_final.py`, S is `utils/step1_sampler.py`, D is `tests/test_discovery_boundary.py`, T is `tests/test_s956a_session_refusal_order.py` and R is `tests/test_step1_random_screen.py`. Lines refer to R4 unless marked otherwise.

## Findings and answers

1. **Prior record omission · Q3.** The direct owner instruction is in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:4489`. Keep the anchor and exact comparison, and register d4 under its landed commit. See also `docs/TODO_CONSOLIDATED.md:588,608`. The note cited in the request is at base D:2332–2338. R4 satisfies it.

2. **Q2 · A suppressed exception is displayed as the cause.** I shortened one real fixture value in `trial_params.distribution_json` to `{"name":` and resumed automatically, following T:235–253. The refusal said `could not be read (StopIteration: 8)`. Its chained exception was `JSONDecodeError: Expecting value: line 1 column 9 (char 8)`. The database SHA-256 stayed unchanged, no second store appeared and the stub remained at ordinal 1. After repairing the fixture, the same study continued at 2.

   On identical inputs `broken` and `{"a":`, R3 reported the JSON error and R4 reported `StopIteration: 0` and `StopIteration: 5`. R3 B:2270–2273 printed the caught error. R4 B:2269–2272,2337,2415–2420 now passes it through S:276–280. That helper takes `__context__` even when the decoder suppressed it with `raise … from None` (`/usr/lib/python3.10/json/decoder.py:352–355`). The trial read is at I:2266–2272 and installed Optuna `storages/_rdb/storage.py:881–889`, `distributions.py:581–592`. I:4538–4543 also passes the misleading text to the uncredited-record handler.

   **Smallest correction.** Keep an explicit cause first. Use implicit context only if `__suppress_context__` is false, otherwise retain the caught exception. Keep the driver extraction. Extend T:235–253 with the truncated value and assert that the refusal contains `JSONDecodeError` and excludes `StopIteration`. Keep the locked-read check at T:201–217.

   **Verified recovery.** With an exclusive lock during an exact checkpoint resume, I got `OperationalError: database is locked`. The database hash, checkpoint payload hashes and lock inode stayed unchanged. A healthy retry completed ordinal 2 in the original study (T:29–47,66–71,156–169). The file and folder refusals now describe what failed without claiming the file exists (B:2278–2299, I:3829–3837, S:294–308,331–349).

3. **Q1 · One listing works. The later partition fallback still treats EIO as absence.** B:2278–2288 and I:3829–3843 filter and sort the returned names directly. The serial second-scan fault continued in the original study, and the partition test still reached the damaged candidate and refused (T:220–232, R:1549–1572). I found no remaining serial redirection in the reviewed path.

   I used the extracted selection and setup block (R:1374–1410) with the fixed-clock collision from R:2322–2348. The sole store was a sampler-tagged `window_opt_1700000000` with one COMPLETE trial. Normally S:343–357 skipped it and the route created `window_opt_1700000000_1` with zero completed trials. I then raised EIO once from the relative-path stat inside I:3860, after sorting and identity lookup succeeded. The next check succeeded. The route returned the skipped original with its one COMPLETE trial. No worker ran or appended a trial. With an empty directory, EIO at either I:3860 or I:3877 still led to creation.

   Both probes use `os.path.exists`, which returns false on OSError (`/usr/lib/python3.10/genericpath.py:16–22`, I:3853–3867,3876–3894). This predates R4. The healthy collision fix is recorded in `docs/exchange/to_beta/X-RANDOM-SCREEN_R2_ALPHA_CLOSING_NOTE.md:9–13`. The failed stat is a separate case from the deferred nested KeyError.

   Keep this with the partition backlog alongside R3 Q3 and the identity-only trial-read limit (S:303–308,346–353, s992a:89). At both probes distinguish FileNotFoundError from other OSError as at S:295–300. The manifest uses one worker (`agent_manifests/window_optimizer.json:265`, I:3562–3567, `docs/TODO_CONSOLIDATED.md:1230`). Serial automatic selection is available through `window_optimizer.py:2224–2238`. WATCHER selects named or fresh at `agents/watcher_agent.py:3512–3519`.

4. **Q3 · Exact amendment verified.** I compared the zero-context diff against all four fields of each tuple, accounting for the existing guarded sections, and independently hashed the raw added lines in order. All three digests match D:2101–2109.

   | File | Hunks | Added | Removed | Registration |
   |---|---:|---:|---:|---|
   | `window_optimizer.py` | 5 | 41 | 3 | D:2153–2160 |
   | B | 21 | 70 | 21 | D:2239–2262 |
   | I | 17 | 71 | 8 | D:2368–2387 |

   All previous tuples match. Two d4 placeholders became `aafa0c0`. B already named it (base D:2135–2137,2207–2209,2303–2305, R4 D:2143–2145,2223–2225,2343–2345). The anchor remains `549b73a`, and the guards, exact replay comparison and runtime comparison are unchanged (D:139–147,1226–1256,1277–1292,2396–2411). In memory I omitted each hunk individually. All 43 omissions failed the hash or exact comparison, including both deletion-only hunks. A one-byte change in each of the 41 ranges with additions independently failed `NS-text`.

## Verification boundary

I activated `~/venvs/torch` and ran from isolated copies under `/tmp/beta-rows-r4.dG80sH7C` with local HOME, caches and temporary files, both WATCHER halt variables unset and main off the import path. I used synthetic data and the stub at `tests/test_step1_b123_published_trial_config.py:123–140,185–203`.

I ran T (**18 passed, 1 skipped** at T:191–192), **G-NONSCREEN**, **G-RESUME-LOCK-NP**, **G-RESUME-ID-NP**, the probes above and `git diff --check HEAD`. All three gates passed. I checked all seven supplied log hashes and read the R3 failure summary. I did not rerun the full mutant sets or remaining suites. The optional export reported the recorded B40 missing schema (`docs/TODO_CONSOLIDATED.md:461`, `integration/sieve_integration.py:313–318`, `core/results_manager.py:138–144`). Full export, live WATCHER behavior, partition workers, real searches, GPU behavior and hit rate were **UNAVAILABLE**.
