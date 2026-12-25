# X-M1-ITEM50 R1 - Alpha review request to Gemini: item 50, the bytes Step 6 reads are the bytes it records

Drafted by one Team Alpha agent (Claude, s790a), 2026-12-24, which wrote none of the code. Codex built the package (cx-lh50); a Claude agent attacked it (l081a: BREAK 0, GAP 4, NIT 3). **Seven files: Step 6, the model factory, `.gitignore`, and four test files, one of them new.** The behaviour is behind a new option, `--strict-inputs`, off by default; no setting turns it on.

## Prior record

**Searches run** 2026-12-24 on main `4128f4f`; document line numbers are of that commit. Record set: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/` and `docs/drafts/`.

- S1 `/bin/grep -rlE 'ITEM50|item 50[^0-9]|strict-inputs|lh50|l081a' <the record set>`: nothing. **No request, review or record of item 50 is on main under that name.**
- S2 `/bin/grep -nE 'same bytes|re-?read|scored file' docs/TODO_CONSOLIDATED.md`: the open row `:207`, among others.
- S3 `git log 36c0a3b..4128f4f` and all files those four commits change: none is a file of the package or one it imports.

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:207` | "Step 6 re-reads the scored file and sidecar after the W2 check: a file swapped mid-run is not caught". OPEN: "Steps 5, 6 and the seal use the same frozen artifacts, or identity is checked on the bytes actually loaded" |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:93` | Item 50, the correction is kept; "Hashes must identify the bytes actually consumed." |
| `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md` Q3; `docs/exchange/from_beta/X-HASH-POLICY_R2_BETA_REVIEW.md` Q8 | Team Beta's measured swap, and its advice to keep the case with that row (both as row `:207` cites them; not re-read) |

| Item | Label |
|---|---|
| A file swapped between two reads of Step 6 | ALREADY RECORDED (row `:207`) |
| The attack's findings | ALREADY RECORDED in `ATTACK_l081a.md`; NEW to the master list |
| The package | NEW |

Nothing here is CHANGES A RULING. **Not searched:** the live hosts, SER8, the private repository, project files outside the repository, `logs/` (the owner's ruling file; the yes below is quoted from item 9's request; the ruling file itself was not read), and the logs behind the READY and the attack.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items, items 25 and 52 (2026-12-23 10:31 AM). **Item 50 is not one of them. The advisor, not the owner, named item 50 for this route** (the lead's brief for this request, s790a). No yes of the owner that names item 50 is quoted here.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- **Review class:** BEFORE COMMIT. The package changes Step 6, which makes and seals the pools. Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit

- **Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`**
- That is `4128f4f` plus four documents under `docs/exchange/` and item 49 (`agent_manifests/prediction.json`, one test, documents); none is a file of the package (`git diff --stat`, lead, 2:15 PM).
- That line is the only place that names the base. This review copy is a clone of main at that commit, with `package_lh50.diff` applied and nothing committed. The build script refuses any other head and checks every sha256 below before and after the package is applied.
- Built on `36c0a3b`, attacked on `d563a51`. On `4128f4f` it applies with no whitespace error and gives the hashes below. No test was run on `4128f4f`.

### Files in the copy

| File | + / − | Lines after | sha256 on the base (before) | sha256 in this copy (after) |
|---|---|---|---|---|
| `.gitignore` | 1 / 0 | 204 | `3333d4bbc07fbe216e972b4976cc81ab5d932c36c9d541a9825a42839aa38875` | `0b8c38404b2df4d116cf87bf67b7a44bfe88a0c1abf452c1607fa8f2e01dd48c` |
| `models/model_factory.py` | 36 / 27 | 386 | `df57119e39eff0a003ddde2822556e480d5ec3f30b2897fc3cd96f70bdbfba85` | `41da7b58b2c6bac93146f3ff4cb118999e99aeb45bb4e619fe8774b51022fbd2` |
| `prediction_generator.py` | 256 / 86 | 2320 | `16dd95680f8c2a9616fb07ac59265f20590e8e66dcfcffcebb2eb1d1f113ebce` | `5b3ad61b42d3a4ace5762e1f7c181ffac88640c8cf1f296791518e1984e8e051` |
| `tests/test_1b_step6_nn_refusal.py` | 6 / 5 | 570 | `8c6b4a2f740afe1e6e3c8f10d98656f2f9a8980aae620ee7669a10b6ff99003c` | `44fa119bde93e58ea3c7ee867e6d4167f80fcbd1a6960adbceadf16d62e3dedd` |
| `tests/test_grading_link.py` | 4 / 1 | 3554 | `aeb603bc44e78699ab130e8388a2a13a328e12976d2153efa02c160d7b32eadd` | `715592aec9b386cadd1fe7cfc1c82eea05bab7f9089ed4c52df3fc3ff4ed1f1e` |
| `tests/test_hash_policy_b1_b6.py` | 19 / 14 | 1674 | `0b35fb285979f9969a085ceafb2a3b5b39fb78a2b28bf68cd2aceb797dffa3f0` | `87ba49209de075a830b61cfd0ff070cfb6dba86ce79dccfbcd1d349832df04b4` |
| `tests/test_item50a_step6_same_bytes.py` | 512 / 0 | 512 | — (new) | `1a44629d9e845cfdab8e783598178b0dd2a0875b3c9ff539a0009c1d6c1ab61a` |

| Record in `docs/drafts/item50_gemini_r1_20261224/` | What it is | sha256 |
|---|---|---|
| `package_lh50.diff` | The diff under review. Read this first | `4a7534d8f20cc7c5848dc0ccab90a650f366376324816508b27e1d3544bcf64e` |
| `READY_lh50.md` | The builder's report (Codex) | `1a2209e9f3a40e104dffd60e594f150b2677863560e7bad68431ba33411459c5` |
| `ATTACK_l081a.md` | The last attack (Claude agent) | `ac8cb9f5cab8e42a086a17b69c56de2e2d729a02834b877acfa00150968fbb53` |

Please reach your own answers from the code first; the attack is one reader's opinion.

## What the package does

All lines are those of the files in this copy; `pg` is `prediction_generator.py`. This holds with `--strict-inputs on` and survivor source `scored` (`pg:1965`, `:2095`); with another source a warning is printed and nothing else changes (`:2096-2098`).

- **Scored rows, history, sidecar** are each opened once; the parsed content and the sha256 come from the same bytes (`pg:1491-1505`, `:1560-1565`, `:2119`, `:2146`, `:2194-2201`).
- **The model file** is copied into a private folder in the working folder while it is hashed (`pg:382-421`, `:425-480`). The sum must equal the one Step 5 recorded in the sidecar. Weights and scaler are both loaded from the copy (`:692-729`), and the factory takes the sidecar already read (`models/model_factory.py:263-298`, `:326`).
- **The seal** names those sums and hashes nothing again (`pg:1837-1877`, `:2231-2239`, `:2281-2286`).
- **Refusals.** A sidecar without the model's sum or without the record of its training input is refused (`pg:650-654`, `:1609-1610`), as is a file that is not a regular file.
- **Signals.** Ctrl-C and SIGTERM are held back while the copy folder is made and removed (`pg:425-480`).
- **Tests.** One new file with 45 cases; three older suites get new anchors because the lines moved.

## The attack's findings

1. GAP 1, open: if Ctrl-C lands in the few steps between putting the two signal handlers back, the run ends as it should, but the package's SIGTERM handler stays installed (11 of 296 points; `pg:445-450`); it matters only to a caller that goes on after a Ctrl-C.
2. GAP 2, open: the copy of a large model file is correct (measured up to 5 MiB plus 7 bytes), but the test model has 12 bytes, so no test notices a fault that cuts the copy short while the seal names the whole file.
3. GAP 3, open: a second generator made from the same configuration object loads the right model but without the strict checks, and says nothing (`pg:500`); `main()` never makes a second one.
4. GAP 4, open: seven other planted faults are not noticed by the new test file; none was seen to make the seal name other bytes.
5. NIT 1, open: a signal during the clean-up of a refusal is dropped, and the run ends as the refusal.
6. NIT 2, open: the planted fault M2 in the 1b suite now proves less than on main.
7. NIT 3, open: the READY's line for the to-do row has moved.

## Other limits

- The READY's first line says "BUILT: partly": the builder had no Optuna or tree libraries; l081a then ran those suites with the real ones.
- SIGKILL leaves the private copy behind, and so can a caller's own signal handler that raises twice (100 of 110 such cases); git ignores the folder.
- Step 5 still reads its training file first and hashes it later; the package does not touch Step 5, so the to-do row is closed for Step 6 only.
- `ENC` in `tests/test_hash_policy_b1_b6.py` is red on main and stays red, now for Step 5's own count (12 reads against 8 expected).

## Proof

Nobody has run a test on `4128f4f`. All numbers are CPU only, on made-up files, by l081a on `d563a51` with real LightGBM and PyTorch.

| Run | Result |
|---|---|
| `tests/test_item50a_step6_same_bytes.py` | 45 passed; on main 40 failed, 5 passed |
| Files swapped while Step 6 runs, option on | 108 swaps: 87 scored, 21 refused; other bytes sealed or recorded: 0 |
| The same, option off | 135 swaps; other bytes sealed or recorded: 54, as on main |
| Off against main | 48 of 48 cases equal without the option, 48 of 48 with `off` |
| 1b and the three vote suites | the same on main and package, all planted faults caught |
| `tests/test_hash_policy_b1_b6.py`, 6 of 12 gates | 5 pass, `ENC` red, on both |
| Signals, default handlers, no SIGKILL | 876 cases, no copy left |

## Scope

In: whether the recorded sums are those of the bytes Step 6 used, with the option on; whether off is main; the copy and its clean-up; the tests. Out: Step 5, the switch-on of the option, the vote and the ranking, the seal's format, and any hit rate. TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. Nothing in this package or its tests measures that. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Can a recorded sum belong to other bytes than those Step 6 used, with the option on?** Follow each of the four files from its open to the seal: `pg:2119`, `:2146`, `:2194-2201`, `:425-480`, `:692-729`, `:2231-2239`, `:1837-1877`. Consider a rename over the path, a rewrite in place during the read, and a change to the private copy between its hash and the loader's open. Does Step 6 read any other file that changes its pools and is not in the seal?

**Q2. What happens with a large model file?** `pg:408-420` (copied in pieces of 1 MiB while hashing), `:458-474` (the copy is closed, then compared), and the place of the copy, the working folder (`:453-455`). Consider a full disk, a short write, the time, and GAP 2: is a test with a file larger than one piece needed before landing?

**Q3. Does off equal main?** `pg:500-502`, `:539-546`, `:668-690`, `:695-705`, `:1562-1569`, `:2121`, `:2150`, `:2234`; `models/model_factory.py:294-298`, `:326`. Is there a path where a changed line acts with the option off?

**Q4. Is every strict refusal right and clean?** `pg:552-561`, `:599`, `:650-654`, `:673-674`, `:757-765`, `:1609-1610`, `:2122-2126`, `:2145-2168`, `:2202-2210`. Is a good input refused that main accepts rightly, and is the older prediction file always moved aside?

**Q5. Is the signal handling worth its size, and is it right?** `pg:425-480`: the order in which the handlers go back (GAP 1), a signal during a refusal (NIT 1), a caller's own handler. Would less code do for the requirement?

**Q6. What must a landing proof run?** `CLAUDE.md:425` (every test file that imports or names a changed path, plus `docs/PROOF_CORE_LIST.md`). l081a did not run: gates `B1` to `B4`, `W2`, `W2R` of `tests/test_hash_policy_b1_b6.py`; all of `tests/test_grading_link.py` but `G58`; `tests/test_ll6_inference_bundle.py`; `tests/test_b94_held_sidecar.py`; `tests/test_grading_code_gates.py`. The loop, walk-forward gate and B150 files that name Step 6 are not mentioned in its report.
