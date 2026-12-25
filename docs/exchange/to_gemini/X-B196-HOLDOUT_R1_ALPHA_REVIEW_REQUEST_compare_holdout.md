# X-B196-HOLDOUT R1 - Alpha review request to Gemini: row B196, Step 5 comparison on the given holdout, with the 20-fold switch on

Drafted by one Team Alpha agent (Claude, s790a), 2026-12-24, which wrote none of the code. Codex built the package (cx-lc196); a Claude agent attacked it (l075a: BREAK 0, GAP 2, NIT 6). **Six files: the Step 5 script, its manifest, and four test files, one of them new.**

## Prior record

**Searches run** 2026-12-24 on main `4128f4f`; document line numbers are of that commit. Record set: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/` and `docs/drafts/`.

- S1 `/bin/grep -rlE 'B196' <the record set>`: ten files: the to-do list; `docs/exchange/to_beta/X-B150-NN-NAN-FILL_R2_*` and `docs/exchange/from_beta/X-B150-NN-NAN-FILL_R2_BETA_REVIEW.md`; seven files in four older landing folders under `docs/drafts/`. Only the to-do rows were read.
- S2 `/bin/grep -rlE 'compare_test_holdout|lc196|l075a' <the record set>`: nothing.
- S3 `git diff --name-only 496fa25 4128f4f`: five commits; none changes a file of the package or a file it imports.

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:500` (row B196) | Compare mode does not pass `--test-holdout` to its children. OPEN, HIGH |
| `docs/TODO_CONSOLIDATED.md:422` (row B119) | The switch `apply_compare_k_folds`, landed `6f70b93`, off by default |
| `docs/exchange/from_beta/X-B150-NN-NAN-FILL_R1_BETA_REVIEW.md:79-87` | Team Beta's measurement: a compare parent asked for 0.30, each child used 0.2. "Forward the supplied fraction to every family and test the effective split and scaler, including that boundary perturbation. Keep the default command unchanged when possible." |
| `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:985`, `:1257` | The same family of fault, for the folds |

| Item | Label |
|---|---|
| The lost holdout share; the switch | ALREADY RECORDED (rows B196, B119) |
| The switch turned on in the manifest | CHANGES A RULING (row B119: "The switch is off by default"); the owner's yes is under "Request" |
| The attack's findings | ALREADY RECORDED in `ATTACK_l075a.md`; NEW to the master list |
| The package | NEW |

**Not searched:** the live hosts, SER8, the private repository, project files outside the repository, `logs/` (the owner's ruling file; the yes below is quoted from item 9's request; the ruling file itself was not read), and the logs behind the READY and the attack.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items, items 25 and 52 (2026-12-23 10:31 AM). **Row B196 is not one of them. The advisor, not the owner, named row B196 for this route** (the lead's brief for this request, s790a). The owner's own yes to the 20-fold switch, 2026-12-24 9:48 AM: "yes", to the question "Do I have your final yes to turn on the 20-fold switch (`apply_compare_k_folds`) in B196's landing?" (as the advisor recorded it, `claude/ADVISOR_TO_LEAD.md`, 2026-12-24 9:49 AM block). It approves the switch; it is not a yes to this review.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- **Review class:** BEFORE COMMIT. The package changes what a WATCHER run of Step 5 does. The manifest is landed by the owner's hand (`scripts/owner_land.py:87`). Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit

- **Base: `e2219096c9e1f5b960b53daab9c188436b73d878`**
- That is `4128f4f` plus four documents under `docs/exchange/`, no code: `git diff --stat`, lead, 2026-12-24 1:40 PM).
- That line is the only place that names the base. This review copy is a clone of main at that commit, with `package_lc196.diff` applied and nothing committed. The build script refuses any other head and checks every sha256 below before and after the package is applied.
- Built on `496fa25`, attacked on `36c0a3b`. On `4128f4f` it applies with no whitespace error and gives the hashes below. No test was run on `4128f4f`.

### Files in the copy

| File | + / − | Lines after | sha256 on the base (before) | sha256 in this copy (after) |
|---|---|---|---|---|
| `agent_manifests/reinforcement.json` | 2 / 2 | 212 | `0b2df6fc7b3c59487f50bbd1f00c25e4dcfca889c7f430693c07ca5e3e5ba21a` | `10f5159baadc2f0b7b910be80014d44cd78c8ab64a31ea5bf8942894b811316e` |
| `meta_prediction_optimizer_anti_overfit.py` | 9 / 0 | 5261 | `781be2e57aa598c77865a4df79bae0337adfe56e215bb44d318eac19b64c2bfd` | `d18b8a8e506c5d0b0439d82a639e18d9ce1f55bc22f2eef386cfa94dbcb0fa03` |
| `tests/test_b136_step5_all_families_failed.py` | 5 / 0 | 1292 | `94a59ace92941b09720ec4b3cc0c6cc02aa4dfd287ff972125ebc01010b7428a` | `d9c702a701ab0b86d0ce3239fa6207e7f6597a102c8fdd697f4a537ba04f7fdb` |
| `tests/test_b35_step2_pin_default.py` | 2 / 2 | 484 | `383b500080e18fa3c830ad7bf96fb5eb8d2745884efd4fea4557bf9fb969b12e` | `473cddd8ec393d159aa8d19094ab750de9896a5e1080400f48e509ba3e0349e7` |
| `tests/test_step5_old_vmap_guard.py` | 13 / 2 | 1324 | `e10e7ade3440b0fb462a84783097b7194c6c2b17e76bc3c441ce730b12f0d74b` | `a3f3e5ec27d497d6cfd34f94cf75b7a07a9e7963a7d76c3cbd7ddbfa8466fca3` |
| `tests/test_b196_compare_test_holdout.py` | 308 / 0 | 308 | — (new) | `739bf90fbad806fe4bd9b1b08763915f074347779c6a9a71e9be51169ac1379e` |

| Record in `docs/drafts/b196_gemini_r1_20261224/` | What it is | sha256 |
|---|---|---|
| `package_lc196.diff` | The diff under review. Read this first | `59ee50aeb7125c57ec3717e70b6c28462f28b4d5e9fa24a1cb3672d5245c86fe` |
| `READY_lc196.md` | The builder's report (Codex) | `cecd7cd3d04bff2440fbf4c1a38a436ad46de076f99821290423ddf1052cde62` |
| `ATTACK_l075a.md` | The last attack (Claude agent) | `8360917c7c8dd99fb5a664bb2b49f324f4d46986a3f00995f0c8408176d84895` |

Please reach your own answers from the code first; the attack is one reader's opinion.

## What the package does

All lines are those of the files in this copy; `mpo` is `meta_prediction_optimizer_anti_overfit.py`.

- **The share.** The parent keeps `--test-holdout` when it differs from the default (`mpo:4967`), hands it to compare mode (`mpo:5052`), and each child's command gets it (`mpo:896`, `:951-952`). With the default 0.2, given or not, nothing is added.
- **The record.** The compare summary (`mpo:913-914`) and each child's sidecar (`mpo:5172-5173`) name the share when it was passed.
- **The switch.** `apply_compare_k_folds` goes from false to true at both places in the manifest (`agent_manifests/reinforcement.json:125`, `:198`), so a WATCHER run passes its `k_folds` of 20 (`:197`) to every child, which today trains at 5. The direct command line keeps the switch off (`agents/registry/parameter_registry.py:381-388`).
- **Tests.** One new file with nine tests. Two older tests take the switch out of the command they give to an old script, after checking that it is there exactly once. One pins the manifest's bytes.

## The attack's findings

1. GAP D1, open: no test notices if the child's own record of the share is lost for a share below 0.2; the command, the split and the summary are tested.
2. GAP D2, stated here: `tests/test_registry_ll_register.py` compares the committed manifest with an old text; by reading it is red on main and stays red after landing, and it is on the core list.
3. NIT M1, open: neither repaired test notices if the old script were to accept unknown options and the switch were left in; the old scripts are fixed commits.
4. NIT M2, open: a missing or doubled switch turns the B136 test red with an unclear message.
5. NIT M3, open: the byte check of the manifest does not see the switch line moved elsewhere in `default_params`; main's does not either.
6. NIT M4, open: a single-model run that writes the share under another name is not noticed.
7. NIT M5, open: three line numbers in the READY are off.
8. NIT M6, open: rows B119 and B196 and Chapter 6 (`:985`, `:1257`) describe the old state until the landing corrects them.

The attack before (l066a) gave eight gaps. The two red tests (G1, G2) and the untested shares (G5; G6 but for D1) are fixed. The other four are limits:

- G3: with few survivors, 20 folds can leave folds with one row, which score 0.0. With 21 made-up survivors all 17 folds scored 0.0; main's 5 folds gave real scores.
- G4: each repeated 20-fold run opens a new study; the older study file stays as it is.
- G7: a share so large that no training rows are left (0.985 of 200 rows) starts all four families before the run fails with exit 3.
- G8: the run time with 20 folds on real rows is not measured. On 200 made-up rows, two trials and three families: 18 s on main, 38 s with the package.

## Proof

Nobody has run a test on `4128f4f`. All numbers are CPU only, on made-up rows, by l075a on `36c0a3b` with Optuna and all four families present.

| Run | Result |
|---|---|
| `tests/test_b196_compare_test_holdout.py` | 9 passed; with main's Step 5 script 6 failed, 3 passed |
| `tests/test_b136_step5_all_families_failed.py`, `tests/test_step5_old_vmap_guard.py` | 210 and 33 passed, on main and package |
| `tests/test_b35_step2_pin_default.py` | 87 passed |
| Team Beta's boundary test, two seeds | 6 of 6 fits moved on main, 0 of 6 with the package |
| Switch off, no share given | commands, files, studies, splits and tree scores equal to main |
| Planted faults | 22 of 22 of the earlier attack caught; 28 of 32 new ones |

The builder had no Optuna, ijson or LightGBM; its red counts for the two large files come from that.

## Scope

In: whether every family gets the given share; whether the default stays; what the switch changes for the person who starts Step 5; the tests. Out: the design of the switch (row B119, landed), the fill settings of row B150, the choice of families, and any hit rate. The share concerns Step 5's split of the survivor rows; it says nothing about future draws. TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. Nothing in this package or its tests measures that. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Does every compared family train and score on the same given holdout?** `mpo:4967`, `:5052`, `:896`, `:926-952` (the child's command), `:2595-2612` (the split, from the share and the split seed), `:5123` (the single-model path). Is there a family, an option or a share for which a child still falls back to 0.2, or gets a value that rounds to another row count?

**Q2. Does the default command stay as it is?** `mpo:4967` compares with the parser's default, so a typed 0.2 leaves no trace. `tests/test_b196_compare_test_holdout.py:171-205`. Is it right that the summary is then silent and only `step5_split.n_test` shows the count?

**Q3. What changes for the person who starts Step 5 with the switch on?** `agent_manifests/reinforcement.json:125`, `:197-198`; how WATCHER builds the command (`agents/watcher_agent.py:2612-2624`, `:3122-3130`); the time limit of a step (`:452-460`, `:3190-3194`); the cap on folds (`mpo:3085`). Consider the time with four times as many folds, and folds with one row (G3, G8). Is anything told to that person when it happens?

**Q4. What happens at the edges of the share?** `mpo:499-518`, `:596-603` (what the parent refuses before a family starts) against G7. Would a refusal in the parent be right, or is the late exit 3 enough?

**Q5. Do the changed tests still prove what they proved?** `tests/test_b136_step5_all_families_failed.py:1216-1221`; `tests/test_step5_old_vmap_guard.py:991-997`, `:1026-1031`; `tests/test_b35_step2_pin_default.py:425-428`; the new cases `tests/test_b196_compare_test_holdout.py:254-308`.

**Q6. What must a landing proof run?** `CLAUDE.md:425` (every test file that imports or names a changed path, plus `docs/PROOF_CORE_LIST.md`). About 60 test files name the manifest or the script. l075a did not run, among others: `tests/test_registry_ll_register.py` (D2), `tests/test_why_report_auto.py`, `tests/test_loop_wiring.py`, `tests/test_step23_auto_proof.py`, `tests/test_switch_check.py`; `tests/test_r22_lightgbm_final_fit_settings.py` did not finish in 560 s, and nobody knows its result on main.
