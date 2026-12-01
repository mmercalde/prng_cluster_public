## Prior record

- Checked Alpha’s S1–S13 against the R1–R4 exchange, the build and attack reports, and the local `OWNER_RULING_*` record. Searched `docs/` for item 4c, history layout, `.ready` reuse, stale and mixed history, partial reload, and ramdisk symlinks. Checked the Beta rulings, proposals, chapter audits, Chapter 9 addendum, consolidated TODO, backlog, leads, and exchange. Searched production Python and shell files in main and the candidate for creation of links in the on-only history directory.
- **ALREADY RECORDED** — R3 Finding 2 and its regression, the s12n T-1 symlink class, the name-only default cache check, and the item 7 provenance conditions. The owner extended the landing authorization to fix 4 and put Beta before the lead proof. The tracked landing note is due at landing. `docs/TODO_CONSOLIDATED.md:39–41,53`, `docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md:41–43`, `logs/e2e_session/OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt:1–4`.
- **NEW** — Fix 4, the independent repeat of the R3 cache check, and s12x’s measurements of N-1 and N-5. **CHANGES A RULING** — None. Search scope excluded rigs, Proxmox hosts, ser8 archives, the private repository, and live run state.

# X-ITEM4C R4 · Team Beta pre-commit review

Date 2026-11-30 PST. Base read `2eb65de4ed69bc51087eda97b1a24f89fb1f3046`. `candidate/` denotes `/home/michael/tfm_worktrees/_land_item4c_v4/`. All eight hashes matched the request. Main `git status --porcelain` at first read follows.

```text
 M docs/exchange/LEDGER.md
?? docs/drafts/item6_v1/PLAN_ITEM6_v2_20261130.md
?? docs/drafts/item6_v1/PLAN_ITEM6_v3_20261130.md
?? docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-ITEM4C_R2_BETA_REVIEW.md
?? docs/exchange/from_beta/X-ITEM4C_R3_BETA_REVIEW.md
?? docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-ITEM4C_R2_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-ITEM4C_R3_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-ITEM4C_R4_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-LOOP-OVERVIEW_R1_ALPHA_REVIEW_REQUEST_reference_doc.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · R3 Finding 2 and Q3 | NO OBJECTION | — |
| Q2 · N-1 symlink guard | SUGGESTION | — |
| Q3 · N-5 and coverage gaps | SUGGESTION | — |
| Q4 · N-3 placement | NO OBJECTION | — |
| Q5 · Landing the reviewed bytes after proof | NO OBJECTION | — |

## Answers

**Q1.** Fix 4 closes R3 Finding 2 and Q3. Both `.ready` deletions are gone, and Phase 2 stages the `on` files in the digest-keyed directory. My scratch check warmed both caches, staged `on` histories, rewrote both default sources, then ran the extracted `off` preload and distribution. With the remote at 85%, v3 left localhost `new/new` and the remote `old/old`. With a WATCHER-managed remote holdout transfer failure, v3 left localhost `new/new` and the remote `new/old`. With no skip, v3 refreshed both. In all three scenarios, v4 and base preserved both sentinels through `on` and read `old/old` on both nodes after `off`. The build log independently records 40-row aggregate equality and a remote job with zero retries for each of the three v4 gates. The attack report records 0 differences from base in 24 stubbed cases. `candidate/run_step3_full_scoring.sh:98–105,294–349,363–386,393–426`, `ramdisk_preload.sh:104–150`, `candidate/generate_step3_scoring_jobs.py:238–248`, `/tmp/beta-item4c-r4.a_f3627i/results.txt:1–9`, s12w `R_item4c_history_binding.txt:60–62,89–91`, s12x attack report `:72–109`.

**Q2.** Record the guard as a follow-up before the first counted `on` run. The attack measured default-name overwrite and a different `off` aggregate with a hand-planted key-directory symlink to the cache root. The launcher validates the path names and the copied bytes. Its copy destinations can still resolve through a link. I found no production path that creates such a link, so this is a theoretical condition for the commit. For the follow-up, check the resolved destination against the expected on-only directory on each node and cover linked destination files as well as linked directories. A check that merely permits paths under the ramdisk needs to exclude the root itself. A serial `on` → `off` fixture should verify the default job-path bytes and aggregate with those links present. If such a link were present during item 7, `off` could consume `on` labels and bias the paired hit-rate difference in either direction. `candidate/utils/step2_config.py:717–750`, `candidate/run_step3_full_scoring.sh:312–349,373–383`, s12x attack report `:113–150,204–221`.

**Q3.** Keep N-5 and the four attack gaps as recorded follow-ups. The expression at line 1102 makes `skip_seen` vacuous in two cases. The WATCHER gate establishes parity with a warm cache and an armed failure. My probe reached the failing copy on v3 only. The hard checks for job-path bytes, node agreement, aggregate, remote execution and zero retries still carry the regression, and the log shows both individual sentinel removals killed in the WATCHER case. Tighten the follow-up to assert the remote cache decision directly, exercise a cold or invalidated cache for an actual failed transfer, and assign a job to the second remote in the three-node case. The attack compared that node’s cache bytes with base, with two chunks available for scoring. `candidate/tests/test_item4c_history_binding.py:1057–1063,1074–1129,1854–1863`, `/tmp/beta-item4c-r4.a_f3627i/results.txt:4–6`, s12w `R_item4c_history_binding.txt:176–180`, s12x attack report `:106–109,223–233`.

**Q4.** Keep N-3 outside 4c as pre-existing. Step 1 rewrites both source files. The baseline preload checks `.ready` and the required filenames, and the independent comparison confirms that both base and v4 can consume the old histories. A stale holdout can change Step 5’s targets, with unknown effect on hit rate. For item 7, verify the histories actually consumed per origin against the declared split and include that evidence in the existing cutoff and study-provenance checks. Use the same eligible unseen draws and actual distinct pool sizes to measure hits against the incumbent and `k/1000`. `window_optimizer.py:1272–1278`, `ramdisk_preload.sh:62–75,104–134`, `candidate/full_scoring_worker.py:728–736`, `candidate/meta_prediction_optimizer_anti_overfit.py:1624–1627`, `docs/exchange/from_beta/X-E2E-GRADE_R1_BETA_REVIEW.md:53`, `docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md:41–43`, `docs/TODO_CONSOLIDATED.md:53`.

**Q5.** No LIVE objection to landing these eight hashes once the lead’s fresh-copy proof passes. The strict `on` compare rule is present, and Phase 6 still gates publication. The s12x report records 0 BREAK. The outstanding proof uses A = `2eb65de` + these bytes and B = `2eb65de`, with 108/108 walk-forward self-tests on both, the 4b and 4c binding checks in their own clones, no A failures beyond B’s known failures, and result files kept in the logs. The owner requires Beta to see any byte change before the proof. Item 7 remains the gate for counted off-versus-on use. `candidate/meta_prediction_optimizer_anti_overfit.py:308–320,360–378`, `candidate/run_step3_full_scoring.sh:641–657,742–768`, `logs/e2e_session/OWNER_RULING_land_auth_4c_outcomeK_20261130.txt:3`, `logs/e2e_session/OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt:1–4`, `docs/TODO_CONSOLIDATED.md:39–43,53`, s12x attack report `:3–7,169–199`.

## Findings

1. **READY wording · NEW.** Line 48 says seven files are byte-identical to v3. The hash comparison confirms six. The launcher and `tests/test_item4c_history_binding.py` changed, as the request and READY’s own landing table report. Use the landing table for provenance. s12w READY report `:48,170–183`.

## Evidence run and read

I activated `~/venvs/torch`, verified all eight SHA-256 values and their v3 comparisons, compiled seven Python sources in memory, and ran `bash -n` on the launcher. The scratch probe used the candidate and base preload and distribution blocks, a redirected copy of the production preload, and local stand-ins for SSH, SCP and headroom. It stopped before coordinator or worker execution. I read the s12w READY and suite logs and the s12x attack report and logs. s12w captured exit 0 for the 4c suite. The s12x suite’s exit code is **UNAVAILABLE**. The lead’s v4 fresh-copy proof, an independent full-suite rerun, real-host results and counted hit rates are **UNAVAILABLE** in this review. s12w READY report `:103–126`, s12w `R_item4c_history_binding.txt:192–193`, s12x attack report `:194–200`, `/tmp/beta-item4c-r4.a_f3627i/results.txt:1–9`.
