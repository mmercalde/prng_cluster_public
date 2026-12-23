# X-B179-FINAL-GRADE-TARGET R1 - Alpha review request to Gemini: no final grade before the target draw is in the graded dataset version (row B179)

Drafted by one Team Alpha agent (Claude, task s631a) and corrected by another (Claude, task s649a), 2026-12-23. Neither wrote any of the code under review. Gemini is the second reader for this row; the approval and two later rulings are quoted under "Request".

## Prior record

**Searches run**, 2026-12-23, on main `aafa0c09e7b9eacc56762ff55225ef9f1540bbb7` (first run by s631a on `eb11b1b`, S1 to S3 run again by s649a):

- S1 `grep -rnE "B179|_hold_until_target|before the target (row )?exists"`, one scope at a time:

| Scope | Lines found |
|---|---|
| `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (this holds `docs/TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md` | none |
| `docs/TODO_CONSOLIDATED.md` | one, row B179 at `:447` |
| `docs/exchange/to_beta/` | five files: X-B133-SEAL-DAMAGE R1, R2, R3 and X-B193-LOST-RECEIPT R1, R2 |
| `docs/exchange/from_beta/` | five files: X-B133-SEAL-DAMAGE R1, R2, R3, X-B193-LOST-RECEIPT R1, X-DESIGN-1219 R1 |
| `docs/exchange/to_gemini/`, `from_gemini/`, `sync/`, `LEDGER.md`, `DEFERRED.md`, `GEMINI_LEDGER.md` | none |
| `docs/drafts/` | none |

- S2 `grep -nE "ABSTAINED|abstention"` over the governing documents in the first two rows of S1: row B179, and `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:83`, which speaks of a declared abstention rule and decides nothing here.
- S3 `grep -rnE "\bM62\b|\bM65\b|\bMA57\b" docs --include=*.md`: tracked records, see question 8.
- S4 `B179` in a line-numbered extract of the owner's ruling file (below, "RF"). The cited lines are in `docs/drafts/b179_gemini_r1_20261223/RF_CITED.txt`.

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| RF:3074-3075 | Option (a) for every state that carries a target; "Fallback e only if a fails its attack." |
| RF:4983 | No switch |
| RF:5054 | Lines with an invalid target keep the grade they have today |
| RF:5093 | Option (i) for one mutant in an existing test, on a condition |
| RF:5263 | The two text lines in `pool_contract.py` (N2) stay |
| `docs/TODO_CONSOLIDATED.md:447` | The defect. It still says "OPEN, not built" and does not hold the option (a) ruling; the lead updates it at landing |
| `docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:377-378` | `PENDING` means the target outcome is not yet in the dataset |
| `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:310` | The loop expects the state `ABSTAINED` for an abstain seal |
| `docs/exchange/to_beta/X-B133-SEAL-DAMAGE_R3_ALPHA_REVIEW_REQUEST_round5.md:40,100` | B179 is its own row, built after B133 lands |
| `docs/exchange/from_beta/X-B133-SEAL-DAMAGE_R1_BETA_REVIEW.md:65` | Beta: B179 "remains separate" |

RF is `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`. It is git-ignored and is not in this review copy. Neither is `docs/exchange/from_beta/`; the relay leaves it out.

**Labels**

| Item | Label |
|---|---|
| The defect, and option (a) as its fix | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:447`; RF:3074-3075) |
| No switch; invalid targets unchanged; option (i); the N2 text | ALREADY RECORDED (RF:4983, 5054, 5093, 5263) |
| Mutants M62 and M65 survive, on the base too (`S10_RESULT.txt`) | ALREADY RECORDED, but only in papers outside the repository (`READY_B179_r1.md` section 5) |
| Mutant MA57 is not applied | Reported as NEW by `READY_B179_r1.md` section 5; not caused by B179 |
| The code that carries out option (a) | NEW, under review here |

Nothing here is CHANGES A RULING.

**Not searched:** VM101, SER8, the rig hosts, the private repository, project files outside the repository, and the original ruling file (only extracts of it).

**The attack record is in this copy:** `ATTACK_s595a.md`, in the records folder. A Claude agent (task s595a) attacked the first package. It is one reader's opinion, not a settled answer. Please reach your own answers from the code first, then compare.

## Request

- Owner approval: Michael, 2026-12-22 6:25 PM, "Approved: act on ADVISOR_TO_LEAD, 6:30 PM block." (ruling file line 4965; given when Codex was to build B179; a Claude agent built it)
- **What that block says about this item** (RF:4972, word for word; the advisor's text, which the owner approved): "**B179 may go to Codex** once s573a's brief exists, if the brief shows no test Codex's sandbox cannot run. By the standing rule, Codex-built code is attacked by a Claude agent and does not go to Beta; for this item the second review is Gemini through the relay, with the owner's yes quoted in the request."
- **Two facts, stated plainly.** (1) The owner's yes was given when Codex was to build B179. (2) A Claude agent built it in the end: s584a the first package, s609a the fix round. The owner had allowed that change of builder on 2026-12-22 8:20 PM (RF:5055): "If cx-b179c ends with no code, move B179 to a Claude builder without asking me again." Gemini wrote none of it.
- **Advisor ruling, 2026-12-23 10:27 AM,** under the owner's delegation of 9:52 AM (the advisor's words, not the owner's): "First the B179 second reading through `scripts/gemini_relay.py` (quota first; quote the owner's 12-22 yes)."
- **Advisor ruling, 2026-12-23 11:17 AM,** same delegation (the advisor's words, not the owner's): "Gemini's reading of B179: go ahead as you propose. Quote ruling-file line 4965 and the 10:27 AM ruling, and state both facts plainly (his yes was given when Codex was to build it; a Claude agent built it). The reviewer's independence is what his yes protects, and Gemini wrote none of it. Add s595a's attack record and check the package applies on `aafa0c0` first."
- The two advisor rulings are quoted as the lead gave them to the drafting agent, which has not seen the ruling file or the delegation itself.
- **Review class:** BEFORE COMMIT (grading code and its tests). Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.
- **Base commit:** `aafa0c09e7b9eacc56762ff55225ef9f1540bbb7`. The package was made on `eb11b1b`; it applies cleanly on this base with the same three resulting files. The landing in between (row B166) changed none of them.
- **This review copy** is made from main `a24257e`: the base commit plus one documents-only exchange commit under `docs/exchange/` (as the lead reported it). On top, uncommitted: `package_b179_r1.diff` applied, this request, and the records folder `docs/drafts/b179_gemini_r1_20261223/`. Line numbers below are those of this copy, unless a line says otherwise.

### Files under review

| File | On the base commit? | sha256 in this copy | Lines (base) |
|---|---|---|---|
| `pool_contract.py` | yes | `5bd23b9077f021f58d606f9c765e06de9fd58e63e169eac449e07367092ae9e6` | 2,641 (2,616) |
| `tests/test_b179_no_final_before_target.py` | no, new | `5803e3cf01ac125dc1f355e3eb8e6041ba1f1bcc4ef7d5d590e81fd33c5a0b9c` | 484 |
| `tests/test_grading_code_gates.py` | yes | `8e23b6b30dd0f04f7128f8d49116c6dd85279d2ab06c0db13071664a3e6368d5` | 728 (721) |

Records, in `docs/drafts/b179_gemini_r1_20261223/`:

| File | What it is | sha256 |
|---|---|---|
| `package_b179_r1.diff` | The whole change against the base commit. Read this first | `5f7075c13a16fef251c62f9181de7abb06ad0cecfb57681a93da6c1b6982044e` |
| `package_b179.diff` | The first build | `c364ab78ba31ee88a4a7064fadbc215af1494aa73504e27b0df498ec5c0dc9c7` |
| `round1_only.diff` | Fix round 1, on top of the first build | `fe6422cd11e4ccd8c3fd2fe38831f8a335bc6ff934fe8c1c00836b09ae7f77fc` |
| `READY_B179.md` | The builder's report, first build (s584a) | `d60df08db74fcc00045b817b86f250ab050bc9639a82160a31a0d4419b74073d` |
| `READY_B179_r1.md` | The builder's report, fix round 1 (s609a) | `304a9dbb87b9a4258c1538c4c008d85abff92033b04f984bc2cd1f0c93caccfa` |
| `ATTACK_s595a.md` | The attack on the first build (s595a). Its line numbers in `pool_contract.py` are the first build's: 2 too low after the docstring | `4c6e65eeb7f792af16e936410062e1f8e2b7bbc8363ea1f864aec1f0ba1485fb` |
| `S10_RESULT.txt` | The lead's runs on VM101, on the first build | `f1148f088b3d704a70eee06ecb9aca9d3a1428c0e6c59234e6302cd7e1bb58b6` |
| `RF_CITED.txt` | The ruling lines cited here, except the two of 2026-12-23 | `2262c20efec0892beed4e46707faba33fa9865b2e0703f66d4cfdbc798f52fe5` |

Code to read beside the change, which the package does not touch: `chapter_13_diagnostics.py:249-316`, `scripts/stage_release.py:395-497`, `agents/watcher_loop.py:960-1043`.

## The defect

1. The sealed ledger holds one record per line. Each names a target draw (date and session).
2. Chapter 13 grades the ledger against one dataset version. States in `FINAL_STATES` (`pool_contract.py:142`) are final: a ledger line with a final grade on any version is left out of all later grading (`final_lines`, `:1816-1817`, and `todo`, `:1913`).
3. On the base commit, an abstention was graded `ABSTAINED` even when the target draw was not yet in the version.
4. When the target arrived in a new candidate version, that line got no grade there.
5. The release needs a grade line on the candidate (`scripts/stage_release.py:434-448`), so it answered "no grade line made against candidate" on every try.

The same held for other final states given early: `ERROR_VALUE`, an unreceipted `ERROR_MALFORMED`, and `SUPERSEDED`.

## What B179 changes

**`pool_contract.py`**

- New helper `_hold_until_target` (`:1318-1330`). It returns `PENDING` in place of a grade when all of these hold: the state is in `FINAL_STATES`; the record is a dict; its target is a valid date and session; that target is not a key of the grading version. The reason text names the held state.
- `grade_record` calls it on its result (`:1359-1362`).
- `grade_ledger` calls it once per ledger line (`:1530`), after row B133's conversion to `ERROR_SEAL_DAMAGED` (`:1523-1529`) and before the line number, line hash and `first_for_key` are set.
- Text only: the docstring's state list (`:20-24`) and the comment above `FINAL_STATES` (`:139-141`).
- Not touched: `FINAL_STATES` itself, the target-level grades (`:1535-1566`), Chapter 13, the release script and the loop. There is no switch.

**`tests/test_b179_no_final_before_target.py`** (new): gates P01 to P12 and E3 (`:182-442`), and eight in-memory mutants, MP1 to MP8 (`:56-77`).

**`tests/test_grading_code_gates.py`**: `load_mutant` (`:59-64`) accepts several edits for one mutant. The mutant "pending graded as miss" (`:631-636`) now makes two edits, because the new hold is a second guard on the same mistake.

## Evidence, each claim with its source

"READY" is `READY_B179.md` (round 0, base `9f3db39`). "READY r1" is `READY_B179_r1.md` (fix round 1, base `eb11b1b`). "Attack" is `ATTACK_s595a.md` and "S10" is `S10_RESULT.txt` (both on the first build, base `9f3db39`). The drafting agents ran no test: every test result below is the claim of the source named.

| Claim | Source |
|---|---|
| New test file: 13 of 13 with the change, 4 of 13 on the base commit | READY r1 section 3 |
| Its mutants: 8 of 8 killed | READY r1 section 3 |
| `tests/test_grading_code_gates.py`: 13 of 13 gates and 13 of 13 mutants killed, with the change and on the base commit | READY r1 section 3 |
| "pending graded as miss": either edit alone passes gate U1; both together fail it at `pending` | READY r1 section 2 |
| Round 0 ran the related suites. One new red, the mutant above, now changed by option (i). Other reds were the same on the base, apart from the to-do check, which is red until the to-do row is updated | READY sections 4 and 6 |
| `tests/test_loop_wiring.py` and `tests/test_loop_entry_replay.py` could not run on the build machine: a host-name check stopped them | READY section 4; Attack section 7 |
| The lead ran both on VM101, on the first build. `test_loop_wiring.py`: 10 of 10, with the change and on the base. `test_loop_entry_replay.py`: 10 passed and 2 failed (E09, E28), the same two on the base | S10 |
| With the hold alone removed, 8 of the 12 tests the B179 file then had fail: P01-P04, P07-P09, P12 (the owner's condition for option (i)) | Attack, first lines and section 3 |
| 4,000 random ledgers graded by the old and the new code: with the target present, every grade equal; without it, a grade differs only where the old code was final on a valid target, and there it is `PENDING` | Attack section 2 |
| No break found; one test gap (G1), closed in fix round 1 by gate E3 | Attack; READY r1 section 2 |
| `tests/test_watcher_loop_lane_a.py` G03 failed once with the change (`IndexError` at `:769`), then passed 6 of 6 alone, with the change and on the base. The attack gives a likely cause, a race in the test, and says it is not proved | Attack section 7 |
| Older suites' own mutants, first build: `test_b183_ledger_header.py` 14 of 14 killed; `test_watcher_loop_lane_a.py` 50 of 51, MA57 not applied; in `test_grading_link.py` M62 and M65 survive and M83 gives no verdict, because its gate G61 is red without the mutant (G61 is red on the base too, READY section 4). MA57, M62 and M65 were rerun on the base: same results | S10 |
| After fix round 1 only the B179 file and `tests/test_grading_code_gates.py` were rerun | READY r1 section 3 |

**No attack on fix round 1 is among these records.** Its change to the old mutant is the attack's own diff, used unchanged (READY r1 section 2), so the attacker wrote that part. Gate E3 and the mutants MP7 and MP8 were written in the same round. Questions 6 and 7 matter for that reason.

**Checked by the drafting agents** (by applying, hashing and parsing; no test run):

- The package applies cleanly to the base commit. The first package plus `round1_only.diff` gives the same three files, byte for byte.
- Round 1 changed no code in `pool_contract.py`: without the module docstring, the syntax tree equals the first package's.
- `pool_contract.py` and `tests/test_grading_code_gates.py` are the same on `9f3db39`, on `eb11b1b` and on the base commit.

`READY_B179.md` ends its section 4 with an unfilled mark, `@@MUT@@`: the result of an extra mutant run is missing there. The result is in Attack section 7, and S10 completes the three suites the attack did not finish.

## Stated limits

1. A final line already written early by the old code is not repaired. For an early `ABSTAINED` or `ERROR_VALUE` on a first record the release still waits, and a newer seal does not free it; an early `SUPERSEDED` or unreceipted `ERROR_MALFORMED` does not block it (Attack section 5; gate P10, `:361`).
2. A line made final on a third version that does hold the target still leaves the candidate without a grade, so the release waits (READY section 5; `tests/test_attack_s474a.py`, A07).
3. A ledger line damaged after an early abstention becomes `ERROR_SEAL_DAMAGED`. READY calls this a new effect; READY r1 and Attack section 5 correct that: the base commit does the same.
4. Each new version without the target adds one `PENDING` line per held record, as for any pending pool today (READY section 5).
5. The two loop suites were run on the first build, not after fix round 1. That round changed only text in `pool_contract.py`.
6. Gate E3 reaches the target-level grades through `grade_ledger` only (READY r1 section 7).
7. Nothing here measures hit rate, and no claim about hit rate is made.

## Scope

In scope: whether the change does what option (a) says, whether it disturbs what reads grades, and whether the tests compare what they say they compare. All of it can be answered by reading.

Out of scope: the choice of option (a), the lack of a switch and the treatment of invalid targets (owner rulings); repairing old grade files; Beta's closed questions on B133 and B193; the sieve, the pipeline steps and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. This change is bookkeeping for grades. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Is the condition complete?** Read `_hold_until_target` (`pool_contract.py:1318-1330`) with `valid_target` (`:293-300`) and `_RowIndex` (`:935-951`). Is there a record that names a valid target absent from the version and still gets a final state? Is there one that is held although its target is present? Include a target row that is present but has an unusable draw value, and a version with a bad or duplicate row.

**Q2. Can a final grade still be written before the target is in the graded version, by any route?** Follow every place that makes a grade: `_grade_one` (`:1192`), `grade_record` (`:1333`), each branch of the line loop in `grade_ledger` (`:1491-1534`), the target-level grades (`:1535-1566`), and what `grade_sealed_ledger` (`:1727`) writes. Is there a writer that does not pass through the hold?

**Q3. Is the hold in the right place in `grade_ledger`?** It runs after B133's conversion and before `first_for_key` is set (`:1523-1533`). Does it leave B133's damage grade and owner notice as they were? Is it right that a held `SUPERSEDED` line is `PENDING` with `first_for_key` false, also when the pinned line now holds other bytes (`:1505-1513`)?

**Q4. Does anything that reads grades go wrong on a `PENDING` line where it used to see a final one?** Consider the pins (`:1818-1831`), the repeat check (`:2014-2022`), `governing_grade` (`:2326`), `counted_view` (`:2532`), `miss_streak` (`:2618`), Chapter 13 (`chapter_13_diagnostics.py:249-316`), the release (`scripts/stage_release.py:434-480`) and the loop's `check_grade` (`agents/watcher_loop.py:1003-1035`).

**Q5. When the target arrives, does every held line get its final grade on that version, so that the release can go on?** Are limits 1 and 2 the only cases left where the release waits for ever because a line was final too soon? If you see another, name the sequence of versions and calls.

**Q6. Is the changed mutant in `tests/test_grading_code_gates.py` still a fair test?** It now weakens two guards at once (`:631-636`). Does gate U1 (`:179`) still show that a target not yet present is never graded as a miss? `load_mutant` pairs the edits with `zip` (`:61`), which drops an unmatched extra edit without a message: does that matter for the edits in this file?

**Q7. What do the new tests not drive?** Known: P09 (`:331`) builds the loop's context by hand; E3 (`:421`) uses `grade_ledger` only; P06 (`:269`) compares against the same code with the hold switched off; P10 (`:361`) imitates the old code by a patch. Does each gate and each mutant really compare what its text says? Which missing case matters most?

**Q8. Three older mutants do not die, or are not applied. Does any of them hide a fault that B179 could cause?** `READY_B179_r1.md` section 5 lists them. S10 shows the same three results on the base. READY r1 says the papers on M62 and M65 surviving are outside the repository; tracked records of 2026-11-29 show them killed (`docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md:121,161`).
- M62 (`tests/test_grading_link.py:454,512`) removes the pin of the first decision. A held line that has `first_for_key` true makes such a pin.
- M65 (`tests/test_grading_link.py:457,537`) concerns the rank score of a sealed cycle.
- MA57 (`tests/test_watcher_loop_lane_a.py:227-228`) looks for a text that `agents/watcher_loop.py:390-391` no longer holds, so it is not applied.

**Q9. Is the text true?** Compare the docstring (`pool_contract.py:20-24`), the comment (`:139-141`), the helper's own docstring (`:1319-1322`) and the stated limits above with the code. Is a limit missing or misstated?
