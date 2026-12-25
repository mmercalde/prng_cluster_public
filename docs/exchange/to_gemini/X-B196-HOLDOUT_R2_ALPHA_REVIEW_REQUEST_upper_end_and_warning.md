# X-B196-HOLDOUT R2 - Alpha review request to Gemini: row B196, the refusal at the upper end of the share and the one-row-fold warning

Drafted by one Team Alpha agent (Claude, s811a), 2026-12-24, which wrote none of the code. Codex built the package (cx-lc196, then cx-ld196 after your R1); a Claude agent read the last round (l106a: BREAK 0, GAP 3, NIT 5). **The diff under review is the change since your R1:** two files, `meta_prediction_optimizer_anti_overfit.py` and `tests/test_b196_compare_test_holdout.py`. The other four files of the package carry the same bytes you reviewed in R1.

## Prior record

**Searches run** 2026-12-24 on main `aaea577369351f6b16f125e6db9e0b83bea727a0`; document line numbers are of that commit. Record set: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/` and `docs/drafts/`.

- S1 `/bin/grep -rlE 'B196' <the record set>`: ten files, the same set as R1's S1 (the to-do list; the B150 R2 request and Beta review; seven files in four older landing folders under `docs/drafts/`).
- S2 `/bin/grep -rlE 'X-B196-HOLDOUT|ld196|l106a|lc196|l075a|s811a' <the record set>`: nothing. Your R1 request, your R1 review and its ledger row are not on main; they are in the records folder of this copy (below).
- S3 `/bin/grep -rlE 'one validation row|empty final training' <the record set>`: nothing.
- S4 `git diff --stat ebb6f68 aaea577 --` the six package files: no change. Between your R1 base `e221909` and `ebb6f68`, one package file changed on main: `tests/test_b35_step2_pin_default.py` (5 lines added by `ebb6f68`), so its "before" digest below differs from R1's; its "after" digest is the same.
- Read at your R1 Finding 1: `docs/CHAPTER_6_AUDIT.md:164-189` (B1, B2), `:318` (D17); `scripts/proof_main_reds.json:5-19` (`tests/test_registry_ll_register.py` red on main); `CLAUDE.md:425-428` and `docs/PROOF_CORE_LIST.md` (the landing proof).

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:514` (row B196) | Compare mode does not pass `--test-holdout` to its children. OPEN, HIGH |
| `docs/TODO_CONSOLIDATED.md:436` (row B119) | The switch `apply_compare_k_folds`, landed `6f70b93`, "off by default" |
| `docs/CHAPTER_6_AUDIT.md:179-189` | B2: the folds WATCHER passes do not reach the compare children (the same family of fault) |
| `docs/drafts/b196_gemini_r2_20261224/X-B196-HOLDOUT_R1_GEMINI_REVIEW.md` | Your R1 review (records folder of this copy) |
| `docs/drafts/b196_gemini_r2_20261224/ATTACK_l106a.md` | The last read of this round |

| Item | Label |
|---|---|
| Your R1 Q3, Q4, Q5 and Findings 1 to 7 | ALREADY RECORDED (your R1 review) |
| l106a's GAP A1 to A3, NIT T1, T2 | ALREADY RECORDED (`ATTACK_l106a.md`); NEW to the master list |
| The switch turned on in the manifest | CHANGES A RULING (row B119: "off by default"); the owner's yes is under "Request" |
| The refusal at the upper end and the warning (the delta) | NEW |

**Not searched:** the live hosts, SER8, the private repository, project files outside the repository, `logs/` (the owner's ruling file; both owner quotes below are taken from your R1 request, not from the ruling file), the logs behind READY and the read.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) The route, as R1's request named it. He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." Ruling file lines 5416 to 5426.
- (b) That trial named items 25 and 52. **Row B196 is not one of them. The advisor, not the owner, named row B196 for this route** (R1's request, (b)). This R2 is the same thread on the same route.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- (d) **The switch is decided.** The owner said yes on 2026-12-24 9:48 AM to `apply_compare_k_folds` on, `k_folds` 20 for all four families, with this landing. This review is about the code. Whether 20 is the right number is his, and is not asked.
- **Review class:** BEFORE COMMIT. The package changes what a WATCHER run of Step 5 does. The manifest is landed by the owner's hand (`scripts/owner_land.py:88`, `agent_manifests/`). Your review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit

- **Base: `cbe9799d3a51be7a298faf45ee37637747223e10`** (main moved from `aaea577` after the searches above: round A of row B129 landed; it changes none of the six files, and the line places of `agents/watcher_agent.py` and the to-do list given here are those of `aaea577`)
- That line is the only place that names the base. This review copy is a clone of main at that commit, with `package_ld196.diff` applied and nothing committed. The build script refuses any other head and checks every sha256 below before and after the package is applied.
- On `aaea577` (s811a, `git archive` tree, `git apply --check -v --whitespace=error-all`): the package applies, 15 hunks, all in place (no offset, no fuzz), and gives the "after" digests below, the same as READY's list.
- Built on `ebb6f68`, read by l106a on `8b4c015`; none of the six files changed after `ebb6f68`. **No test has been run on this base or on `aaea577`.**

### Files in the copy

| File | sha256 on the base (before) | sha256 in this copy (after) |
|---|---|---|
| `agent_manifests/reinforcement.json` | `0b2df6fc7b3c59487f50bbd1f00c25e4dcfca889c7f430693c07ca5e3e5ba21a` | `10f5159baadc2f0b7b910be80014d44cd78c8ab64a31ea5bf8942894b811316e` |
| `meta_prediction_optimizer_anti_overfit.py` | `781be2e57aa598c77865a4df79bae0337adfe56e215bb44d318eac19b64c2bfd` | `be2d2490cf4e1b05ba2621ee038aa1f5daea1fd86b9549a107d5bcb7f444234a` |
| `tests/test_b136_step5_all_families_failed.py` | `94a59ace92941b09720ec4b3cc0c6cc02aa4dfd287ff972125ebc01010b7428a` | `d9c702a701ab0b86d0ce3239fa6207e7f6597a102c8fdd697f4a537ba04f7fdb` |
| `tests/test_b35_step2_pin_default.py` | `32168f3064b2e4e1176fedc81b7f60dd18cbd13370d393b5629e5258e4d7de3b` | `58150a980b93e4a5e4c28e4dbc5f274faa6e302b325302488979e2b5d97d270c` |
| `tests/test_step5_old_vmap_guard.py` | `e10e7ade3440b0fb462a84783097b7194c6c2b17e76bc3c441ce730b12f0d74b` | `a3f3e5ec27d497d6cfd34f94cf75b7a07a9e7963a7d76c3cbd7ddbfa8466fca3` |
| `tests/test_b196_compare_test_holdout.py` | — (new) | `d33065dc6a091a62b495da7c0da102c6d268e12f890c2c69981103d35451c7f9` |

| Record in `docs/drafts/b196_gemini_r2_20261224/` | What it is | sha256 |
|---|---|---|
| `delta_since_r1.diff` | **The diff under review. Read this first.** The package you reviewed in R1 (cx-lc196) against this one (cx-ld196), both on the base. 10,421 bytes, 7 hunks, 153 lines added, 4 removed | `fe518c7ce5c8f5a68bbf8539a84293425bbfbe60430b46505995a422261a7be3` |
| `package_ld196.diff` | The whole package, as applied in this copy | `7a90a8a53531bc8ebfd94e7c6ac4a761ecddfaf11988472bf7e05d719d49131b` |
| `READY_ld196.md` | The builder's report (Codex) | `3238f9505d9b1c0b99956eafe7c0085c328b964777b7c949b7b769ae1e639b05` |
| `ATTACK_l106a.md` | The last read (Claude agent) | `98053514e2b324b836d9fc0466fee65fb3493eb4a86c26a610288880326b1ace` |
| `X-B196-HOLDOUT_R1_ALPHA_REVIEW_REQUEST_compare_holdout.md` | R1's request | `ca980c8750f8ee0c967fe3c6d65f812896c178112b32efd7642073594d1ffd69` |
| `X-B196-HOLDOUT_R1_GEMINI_REVIEW.md` | Your R1 review | `f0b49c6df78cd8f7fe3172871a88e97fb5da469f66d879a4922dd84ad70b014a` |

`delta_since_r1.diff` holds the same added and removed lines as the builder's own `delta_since_lc196.diff` (one added blank line sits one line apart; both turn the R1 files into the same bytes). Please reach your own answers from the code first; the read is one reader's opinion.

## What became of R1

All lines are those of the files in this copy; `mpo` is `meta_prediction_optimizer_anti_overfit.py`, `t196` is `tests/test_b196_compare_test_holdout.py`.

| R1 point | What changed | Where | Test |
|---|---|---|---|
| Q4 (OBJECTION LIVE) and Finding 2: a share too large starts all four families, then exit 3 or a raw `ValueError` | Refused before any family: when the final split of the fit would have no training or no validation row, exit 1 with a `[B136]` line, in compare and single mode. Windows of 5 rows or fewer are left to the fit-failure path, as before | `mpo:600-611` (check), `:5024-5036` (exit 1), the split it mirrors `:2941-2945`, `:4384-4388` | `t196:322-364` `test_holdout_cut_before_any_family`, 7 cases × 2 modes |
| Q3 (SUGGESTION) and Finding 3: one-row folds score 0 with no word | A warning, once per family run, before the trials: `[S124] <n> training rows across <k> folds leave some folds with one validation row. Each such fold scores 0.` The fold count and the scores are not changed | `mpo:2891-2898`; the fold count `:3097-3102`, used again at `:3402-3411` | `t196:367-440` `test_single_row_fold_warning` (17/17, 39/20, 40/20) |
| Q3, Finding 5: `agents/watcher_dispatch.py` has no Step 5 timeout override | Not changed; stated as a limit in READY | `agents/watcher_dispatch.py:971`; `agents/watcher_agent.py:5423` | — |
| Q5 Defect 1 (= l075a D1): the child's record of a share below 0.2 not tested | Each child's record and all four archived sidecars are checked | `t196:287-293` | `test_requested_fraction_below_default` |
| Q5 Defect 2 and Finding 4: an empty loop could pass | Exit 0 of all three runs and all four families checked before the loop | `t196:159-160` | `test_precise_fraction_and_study_identity` |
| Findings 6, 7, Q6: the landing proof (land_defaults, `todo_landing_check.py`, the unrun files) | Not part of this package; for the landing proof | `CLAUDE.md:425-428` | — |

## What the read found (l106a, on `8b4c015`)

- **GAP A1:** the warning's row count is not tested; a line counting all rows instead of the train+val rows passes all 26 tests (`t196:377` sets the two equal).
- **GAP A2:** the numbers inside the new refusal are not tested; the test reads only the start and the end of the line (`t196:360-364`).
- **GAP A3:** READY does not say that the warning can also appear with no new option.
- **Not caught by any test** (4 of 32 planted faults): U7 (A2), W5 (A1), C3 (a single-model run writing the share under another name, l075a M4), K9 (the manifest byte check blind to a moved switch line, l075a M3). l075a's M1 (P10) is also still not caught.
- NIT T1: the line says "some folds" also when every fold has one row. NIT T2: three line numbers in READY hold on its own base only.

**The new warning can also appear without the new option:** a direct run with the default 5 folds prints it when there are fewer than 10 train+val rows (l106a section 7: single xgboost, 10 rows). WATCHER's 50-row floor (`agents/watcher_agent.py:270`) gives at least 40 train+val rows at 0.2.

## Scope

In: the two changed files of the delta, and how they meet the four unchanged ones. Out: the number 20 (the owner's), the design of the switch (row B119), the fill settings of row B150, the choice of families, run time on real rows (G8, unmeasured) and any hit rate. The share concerns Step 5's split of the survivor rows; it says nothing about future draws. TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. Nothing in this package or its tests measures that. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. The upper end.** `mpo:600-611` against the split it guards: `_create_splits` (`mpo:2603`), the fold count `mpo:3097-3102`, the final splits `mpo:2941-2945` and `:4384-4388`, the window test `mpo:190-197`, and the exit `mpo:5024-5036`. Does the refusal let through a share that then ends in an empty or failing split, or refuse one that would have trained?

**Q2. The warning.** `mpo:2891-2898`, the fold count `mpo:3097-3102` and the objective `mpo:3402-3411`; the scores of a one-row fold `mpo:1977`, `:2026`, `:2071`, `:2142`, `train_single_trial.py:289`. Can the warning change a score, a study, an identity or a record? Are its words true?

**Q3. The two strengthened tests.** `t196:159-160` and `t196:287-293`. Do they now catch the faults of your R1 Q5?

**Q4. Off.** When neither `--apply-compare-k-folds` nor `--test-holdout` is given: `mpo:4984`, `:5056-5069`, `:960`, `:922`, `:5189-5190`, and the refusal `mpo:600-611` at the default 0.2. Does anything differ from main, beyond the warning line?
