# X-M1-ITEM26 R1 - Alpha review request to Gemini: a retrain that WATCHER approved is checked on held-back draws, then goes live whole (M1 item 26, behind item 59)

Drafted by a Team Alpha agent (Claude, s839a), 2026-12-25, which wrote none of the code. A Claude agent attacked the package (l162a), another read the correction (l166a); the builder's last round is l169a. **Round 1: Gemini has not seen item 26.** Item 59, on which it stands, had its own Gemini review (the lead's word; that review is not on this base).

## Prior record

**Searches run**, 2026-12-25, on `e08f9ba644ac26539ce91c08cf7dad38e92a5394`. "The record set": `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (also covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`. Hits were read as lines, not as whole documents.

- `git grep -lE 'ITEM26|item 26\b|ITEM59|item 59\b|retrain_swap|retrain_check|retrain_histories'` over the record set: the to-do list and the six files of the item 25 and 25B threads.
- `git grep -lE 'l162a|l164a|l166a|l169a|s839a'` over the record set and `docs/drafts`: none.
- `git ls-tree` of `to_gemini/` and `from_gemini/`, and `docs/exchange/GEMINI_LEDGER.md`, for items 26 and 59: none.
- `grep -nwE '26|59|25'` in the four-track handoff; `grep -nE 'item 26|trigger_approver'` in `docs/WATCHER_POLICIES_REFERENCE.md`.

| Item | Label and place |
|---|---|
| WATCHER approves a retrain only on item 26's verified grade | ALREADY RECORDED (row B225, `docs/TODO_CONSOLIDATED.md:561`; `docs/WATCHER_POLICIES_REFERENCE.md:116-170`) |
| Item 26 reuses staging and comparison, "no second gate" without the owner | ALREADY RECORDED (`docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:87`); his approval is (d) below |
| Findings of l162a and l166a | ALREADY RECORDED in those reports; what became of each, below |
| The package | NEW to review |
| Anything that changes a ruling | none found |

**Not searched:** the ruling files in `logs/`, git history, VM101 outside the repository, SER8, the private repository.

## Request

- Owner approval: Michael, 2026-12-25 10:31 AM, "yes", to the advisor's question "May Gemini review items 19, 26, 35 and 43?" (passed on by the advisor at 10:33 AM)
- (a) The route: on 2026-12-23 10:31 AM he answered "yes to both- after sending post the m1 list" to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items, items 25 and 52 (2026-12-23 10:31 AM). **Item 26 is not one of them.** His yes by name is the first line of this section. The trial and (c) speak of Codex-built code; item 26's rounds (l158a to l169a) carry the names of Claude agents. Codex built the first package (cx-lv26, 2026-12-24); Claude agents made the corrections from l158a on.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- (d) **His words on item 26 itself** (what to build, not the review). 2026-12-24, 7:11 PM:

  > OWNER RESPONSE - TEAM BETA CONCURRENCE  
  > Approved:  
  > - Broken: refuse below 75 hits out of 300 for the 300-number pool.  
  > - Worse: refuse when the candidate produces more than 10 fewer hits than the incumbent for the 100-number pool.  
  > Beta independently verified the probability calculations, noting that the second calculation assumes independent model outcomes.  
  > These are initial rejection safeguards, not evidence of improvement. Preserve the existing learning and walk-forward evaluation mechanisms.  
  > Keep both values configurable. Let subsequent controlled practice runs inform any necessary adjustments.  
  > No additional statistical framework, test architecture or development requirements are requested.  
  > Proceed with item 26.  

  2026-12-24, 8:07 PM, the part on item 26:

  > Item 26: No. If the incumbent exists but the comparison cannot be completed, retain the incumbent and record the reason. Passing the broken-model safeguard alone does not satisfy the worse-model safeguard.  
  > Initial deployment without an incumbent is a separate case.  

- **Review class:** BEFORE COMMIT. Not binding, holds nothing; the lead checks each finding at its lines, the owner decides.

### What the package does

Line numbers are those of the copy. `check` is `agents/retrain_check.py`, `swap` is `agents/retrain_swap.py`, `approval` is `agents/watcher_trigger_approval.py`, `dispatch` is `agents/watcher_dispatch.py`.

1. WATCHER reads the counted grade again before it approves (`approval:116-176`).
2. It works in a clone beside the live folder (`check:96`, `:543`). There Steps 3 and 5 train a **twin** without the last 300 draws (`:551`), and the existing vote program votes on those 300 (`:428-459`).
3. The twin is refused below 75 hits with the 300-number pool, or with more than 10 fewer hits than the live model with the 100-number pool (`swap:392-397`).
4. If it passes, Steps 3 and 5 train again **on all draws** (`check:593`). That second model goes live by renames, its record last (`:151-160`), then Step 6 runs (`:649`). It is not itself voted on.
5. A kill or disk fault on the way is finished, or put back, at WATCHER's next look (`:179-294`).

**Two facts to judge, not hidden:**
- The live model itself is not scored, because it may have been trained on some of the 300 draws. The package goes on only when the live model's **recipe** (survivors file, Step 2 pin, settings and programs of Steps 3 and 5; `swap:41-81`) equals the retrain's, and then counts the twin's votes for both sides (`check:510`, `:563`). The difference is 0 by construction, so **the limit of 10 can refuse nothing today**. Another recipe means no comparison, and the live model stays.
- Without a live model the request waits for the owner (`check:504`, `:474-485`).

### On and off after the landing

- **Off:** `retrain_histories.mode` is `off` (`watcher_policies.json:17-19`) and `trigger_approver.retrain` is `person` (`:215`). The check runs only for a retrain WATCHER approved. The numbers stand in `retrain_swap` (`:61-70`), which has no switch of its own.
- **On all the same:** Step 5 writes `retrain_recipe` into each model's record (`meta_prediction_optimizer_anti_overfit.py:5183-5187`); see also Q6.
- **What turns it on:** both switches, and a live model with the matching recipe. The first integrated practice run (2026-12-25) went without this package; the first run meant to use it is a later practice run, with his yes for that run; `scripts/practice/run_practice_loop.py` sets neither switch, so they are set in that run's own workspace. It is also the first run of the real clone program and the real Steps 3, 5 and 6 with this check.

### The copy and the records

The copy is the base, plus item 59's package, plus `package_i26_behind_59.diff` (12 files), nothing committed. Together they give the builder's tree byte for byte, except two lines of `tests/test_switch_check.py` that only item 59 has. **Read `package_programs.diff` first** (7 files); the two new files, nearly half of it, are easier to read in the copy.

In `docs/drafts/item26_gemini_r1_20261225/`:

| File | sha256 |
|---|---|
| `package_programs.diff`, the programs | `28d67233ce716af3a0c310f479e402780960be0c9cd53bf767ff4c7e8c8acab2` |
| `package_tests.diff`, the tests | `3ff65f623c3cfda6dc697a5faf0a894b6cbeb1a2f2e3fd25031fb3c9f5c6ab5f` |
| `package_i26_behind_59.diff`, both, as it lands | `23779d0b37ebbcb60a22f431c32cbf3bca69be06267a3cbe6fbb1a527912fe1d` |
| `READY_l169a.md`, builder, with all limits | `84a853e8319493baba7c8590ec49dc5da06107be871fc5ebe8e22b320529b17c` |
| `delta_since_l166a.diff`, the last round | `0d3043a4c95de4074a5875eabbe400011ef9952fd5cb6be1e777f5cf3fc65434` |
| `READY_l164a.md`, the round before | `62ca0d5ce57c055d4de19a99be99ea57e2e2429b92b34ad43ac7d71c978def96` |
| `ATTACK_l162a.md`, the attack | `ffb32ab24fcf45ebd8d8932400151724927c6bd33aa004c9d70c80941d717767` |
| `ATTACK_l166a.md`, the read | `9e596784d8be8a5ef2265a84c0343b7a832270e3e1dd777c2bfbd5decdb67000` |

Please reach your own answers from the code first.

## The attack and the read, one line per finding

**l162a: BREAK 4, GAP 5, NIT 4.**
- BREAK 1, the vote program refused the command: **fixed** (`check:439`).
- BREAK 2, a half-new live folder and false words: **fixed** (`:125-234`).
- BREAK 3, an older model over a newer one after a kill: **fixed** (`:195-210`).
- BREAK 4, `holdout_quality.py` missing from the recipe: **fixed** (`swap:42`).
- GAP 1, 18 of 33 planted faults not caught: **partly**; seven were still not caught in l166a.
- GAP 2, his No during a training not asked again: **fixed** (`check:609`).
- GAP 3, Step 5 writes the recipe with the switches off: **stated** (READY limit 17).
- GAP 4, no reason for a failed training: **fixed** (`dispatch:817`).
- GAP 5, his No without a draw is dated in UTC: **stated** (limit 12).
- NIT 1 and 2, wrong limits found late, unclear words: **fixed** (`swap:296`).
- NIT 3, Step 6 marked before it starts: **fixed** (`check:305`).
- NIT 4, two decision lines go with the clone: **stated** (limit 18).

**l166a: BREAK 0, GAP 6, NIT 5.**
- GAP 1, a newer model replaced in the last moment: **narrowed** by one more comparison (`check:154`); the rest is limit 1.
- GAP 2, wrong words for a folder mixed by hand: **fixed** (`:204-208`).
- GAP 3, silence when Step 6 does not start: **fixed** (`:297`, `:653`).
- GAP 4, a second retrain over an open one: **fixed** (`:78`, `approval:1141-1144`, `dispatch:698-704`).
- GAP 5, a retrain lost without a message after a kill: **fixed** (`check:262-274`).
- GAP 6, 12 planted faults not caught: the three that were ordered (d16, d21, d24) are **caught now**.
- NIT 1, a record that stays "not finished": **fixed** (`:289-293`).
- NIT 2, Step 6 may run two or three times: **stated** (limit 5).
- NIT 3, the same notice twice: **changed**, the second says the retrain is closed.
- NIT 4, a No in the first training is seen after the second: **stated** (limit 10).
- NIT 5, copies compared twice: **unchanged**.

## Proof

The builder's runs on this base (`READY_l169a.md`), CPU only, no training: `test_retrain_histories.py` 211 passed; `test_retrain_swap.py` 61 passed and 1 failed (`test_step6_loads_cpu_fixture[None]`, no NVIDIA driver there); `test_watcher_trigger_approval.py` 244; `test_why_report_flags.py` 32; `test_attack_s467a_b143_b144.py` 26; `test_watcher_safety_repairs.py` 21 of 21; item 54's two files 46 and 67. One fault at each disk step of going live: 221 cases, after the next look 96 all new, 125 all old, none mixed. **Steps, vote program and clone maker were stand-ins there.** Not run: the landing proof, any test on this copy, a neural net vote on a GPU.

## Scope

In scope: `package_programs.diff`, and item 59's lines only where this package changes or calls them. Out of scope: the rest of item 59, item 54, the owner's numbers, the sieve and the training itself. Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than `k/1000` on draws the sieve never saw.

## Questions

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code. A limit already in `READY_l169a.md` is recorded; say so if you think it is worse than stated.

**Q1. Can a kill or a disk fault leave a live folder that mixes two models, and that WATCHER's next look neither repairs nor reports?** `check:125-176`, `:179-234`, `:237-294`; the order model, binding, rows, record `:598-616`; test `tests/test_retrain_histories.py:1472`, `:1629`. Limits 1 and 2.

**Q2. Can a retrain that WATCHER approved go live without its twin having passed?** Who needs the check `dispatch:608-626`, `:705-709`; the verdict `check:562-591`; the second training and its record `:411-425`, `:593-606`; the equal recipe `swap:41-81`, `check:510`, `:548`. Is there a difference between twin and final model, beyond the 300 draws, that the check overlooks?

**Q3. Are the edges exact, on the same 300 draws for both sides?** 74 refused and 75 passes, 11 fewer refused and 10 fewer passes: `swap:384-397`; the 300 draws `check:366-374`, `:516-517`, `:557-566`; the ranking `swap:312-326`; tests `tests/test_retrain_swap.py:43`, `tests/test_retrain_histories.py:1353`, `:1572`.

**Q4. When no comparison is possible, does the live model always stay, with the reason in the record and a word to the owner?** `check:386-408`, `:504-519`; `dispatch:539-547`, `:705-719`; `approval:976-1005`; test `tests/test_retrain_histories.py:1374`. Is there a refusal that he is not told?

**Q5. Can a second retrain start, or spoil the copies, while a first one is still going live?** `check:74-93`; `approval:38-40`, `:1108-1144`; `dispatch:698-704`; test `tests/test_retrain_histories.py:1793`. Limit 8.

**Q6. With both switches as shipped, what differs from main plus item 59?** Known: the recipe in Step 5's record. Please look at `dispatch:146-148`, `:411-449`, `:698-704`, `:920-949`; `approval:1108-1118`; `chapter_13_triggers.py:709`, `:744-772`; `meta_prediction_optimizer_anti_overfit.py:4742-4750`, `:5065-5067`.
