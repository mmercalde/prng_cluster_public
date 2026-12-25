## Renewed 2026-12-24, 6:50 PM (lead): it lands ON

The owner, 2026-12-24 6:10 PM: "Use disabled landings only when technically necessary." Nothing technical forbids this one, so three small changes were put on top of cx-lm50, and where a sentence below still says "off as shipped" for WATCHER or the loop, this section governs:

- `agent_manifests/prediction.json`, `default_params`: `"strict_inputs": "on"`. WATCHER builds Step 6's command from these values (`agents/watcher_agent.py:2747-2754`), and the loop starts its steps through the same function (`agents/watcher_loop.py:1865`, `:1962`), so this one line reaches both. The loop's own settings needed no line.
- `agents/watcher_applied_types.py`: the name, with its two values, in the record of what each step was given.
- `tests/test_b35_step2_pin_default.py`: the test that pins this file word for word takes the new entry out first, as it does for B119's and B137's entries.
- One new test, `test_shipped_step6_command_is_strict` (WATCHER and loop). Run by the lead on `7fae296` with this package: 2 passed; with the line taken out of the settings file both turn red; the two tests that pin or cover the file passed. Everything else is the finisher's.

**What changes for a run:** a Step 6 that WATCHER or the loop starts reads each of its files once and uses exactly the bytes it hashed; a file that does not match its recorded sum stops the run with a named reason. **Limit 1 now acts:** a recorded model sum that is there but null or not text is refused; Step 5 always writes a computed sum. A person who starts `prediction_generator.py` by hand still chooses the option himself (default `off`). **To take it back:** `"off"` in the same line.

The package is ten files now (`landing_paths.txt`), the sums are those on `7fae296`, and because of the settings file the one commit goes by the owner's hand. Not reviewed again by Gemini: the program is unchanged, `on` is the state it was attacked and reviewed in.

## Prior record

**Searches run** (task s809a, 2026-12-24, worktree HEAD `c72540e`). Record set: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, and for S1 also `docs/drafts/` (this folder left out).

- S1 `/bin/grep -rlE 'ITEM50|item 50[^0-9]|strict-inputs|lm50|l108a|l081a' <the record set and docs/drafts>`: **nothing.** No request, review, ledger line or record of item 50 is on main.
- S2 `/bin/grep -nE 'Step 6 re-reads|bytes actually' docs/TODO_CONSOLIDATED.md`: the row that holds item 50's subject, `:221` (it was `:215` on `8b4c015`, the base of the last round and of the read; `:207` on `4128f4f`), read in full; and rows B94 `:411`, B142 `:459` (keyword hits about Step 5; not this subject).
- S3 `/bin/grep -rlE 'actual.byte|bytes actually (loaded|consumed|used)' <the record set>`: the to-do and seven Beta reviews; of these the to-do row cites `X-GRADING-LINK_R2` Q3 and `X-HASH-POLICY_R2` Q8 (names only; the Beta files were not re-read). The others (`X-U34B-DESIGN_R2`, `X-GCVM-LOCATED_R1`/`R2`, `X-B94-COMPARE_R3`, `X-ITEM6-PLAN_R1`, `X-HASH-POLICY_R1`) were not opened: keyword hits, not findings.
- S4 `/bin/grep -nE '^\| B23[3-9] ' docs/TODO_CONSOLIDATED.md`: none (no row B233 exists; none is needed, see "The to-do").
- S5 `git diff --name-only 8b4c015 HEAD`, outside `docs/`: `agents/watcher_loop.py`, `utils/dataset_release.py`, `scripts/outcome_known_backfill.py` and seven test files. None is a file of the package. `agents/watcher_loop.py` imports `prediction_generator` (`:851`); none of its changed lines names it.
- S6 `scripts/owner_land.py:84-92`, `:242-250`, `:536-550`; `scripts/gate12_parity_gate.py:174-185`: which paths the script refuses.
- S7 the inputs (`~/s809a_inputs`, 26 files, `sha256sum -c --quiet SHA256SUMS_lead` exit 0) and item 41's landing set on main (`docs/drafts/m1_item41_landing_set_s784a/`) as the form.

**What the owner asks, word for word**

- `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:93`: "| 50 | Retain the demonstrated actual-byte identity correction, not a second seal or commitment mechanism. Before resuming, confirm the brief and patch contain no withdrawn declared-test obligation. Hashes must identify the bytes actually consumed. |". Workstream 4 (`:66`): "complete only the actual-byte consistency defect in 50".
- `docs/TODO_CONSOLIDATED.md:215`, named by the brief: on `c72540e` this line is the grading-link row ("— / 4 | Grading link: Step 6 seals the pool, Chapter 13 grades it; W2 inside", LANDED `d1dfa3f`), which says "Step 6 W2 binds scored rows to the training file by sha256". **It does not hold item 50.** The line the brief means moved: the row that holds it is `:221`, which asks: "Before counted W2 use: Steps 5, 6 and the seal use the same frozen artifacts, or identity is checked on the bytes actually loaded", "the general fix is still OPEN, a precondition of the counted route", "This row stays OPEN (Beta X-HASH-POLICY R2 Q8: keep A4 with this row)".
- `CLAUDE.md`, "Necessity before development" (Gemini's finding 1 says the request did not cite it): "Every development assignment must establish: The existing owner requirement. What TFM already provides. The exact remaining operational gap. Why configuration or reuse is insufficient. The smallest sufficient action." The brief of s809a states the five; this set is reuse, documents only.

**Labels**

| Item | Label |
|---|---|
| Step 6 hashes and reads its inputs apart, so a swap mid-run is not caught | ALREADY RECORDED (to-do `:221`; handoff `:93`) |
| The package, its rounds, l081a, Gemini R1, l108a | NEW to main (S1: none on main) |
| Every limit below | ALREADY RECORDED in `ATTACK_l081a.md`, `X-M1-ITEM50_R1_GEMINI_REVIEW.md`, `ATTACK_l108a.md` (this set lands them); NEW to the to-do (written into row `:221` by `todo_edit.diff`) |
| `ENC`, `G61` red | ALREADY RECORDED (l081a section 2; l108a section 7; earlier proof records on main) |
| The brief's `TODO_CONSOLIDATED.md:215` is the grading-link row, not item 50's | NEW, records only |
| Anything that changes a ruling | none |

**Not searched:** the host beyond this worktree and its scratch, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner's ruling file; the approval below is quoted from the Gemini request, not read), project files outside the repository, the builder's scratch `/tmp/cx-lm50.unNBZq` and l108a's probes (not given), `package_lh50.diff` (not given), the seven Beta reviews of S3 beyond their names.

## What lands

**Base: `c72540e3bd1280c4d78203f8b63880cf7452d542`** (main, item 41). Proof and scratch folders: none left (s809a's trees under `/var/tmp/s809a_t` are removed at the end of the job).

**One commit, 21 paths** (`landing_paths.txt`): the package's seven files, the to-do, the Gemini ledger line, request and review, three records, and this folder's top level. No path is refused by `scripts/owner_land.py`; **by hand: 0**.

**The package as it applies on `c72540e`.** `package_i50_land.diff` is cx-lm50's `package_lm50.diff` byte for byte (sha256 `c9f27bae…a62288a2`, 74,679 bytes). On a `git archive c72540e` tree after `git init`, `git apply --check -v --whitespace=error-all` passes for all seven files, and `git apply -v` reports each "Applied patch … cleanly" (no offset, no fuzz). The files then hash:

| File | sha256 after the package |
|---|---|
| `.gitignore` | `0b8c38404b2df4d116cf87bf67b7a44bfe88a0c1abf452c1607fa8f2e01dd48c` |
| `models/model_factory.py` | `41da7b58b2c6bac93146f3ff4cb118999e99aeb45bb4e619fe8774b51022fbd2` |
| `prediction_generator.py` | `2d22cd349f1a8e9ec907a9e2ce6448d5309fad997891d1d399340dcebf718a70` |
| `tests/test_1b_step6_nn_refusal.py` | `44fa119bde93e58ea3c7ee867e6d4167f80fcbd1a6960adbceadf16d62e3dedd` |
| `tests/test_grading_link.py` | `715592aec9b386cadd1fe7cfc1c82eea05bab7f9089ed4c52df3fc3ff4ed1f1e` |
| `tests/test_hash_policy_b1_b6.py` | `87ba49209de075a830b61cfd0ff070cfb6dba86ce79dccfbcd1d349832df04b4` |
| `tests/test_item50a_step6_same_bytes.py` (new) | `c87b4b0479da70f36a6bdc1045dde0a1df17f90d4072a2de2e2ec2699694510e` |

**All seven equal READY_lm50's list (`:59-65`).** There is no difference to explain: `git diff --stat 8b4c015 c72540e -- <the seven paths>` is empty, so items 17, 19 and 41 (and 45, which is `8b4c015` itself) changed none of them. The bytes built, attacked and read are the bytes that land. The whole set (package, `todo_edit.diff`, `exchange/gemini_ledger_i50.diff`) also applies together on one fresh `c72540e` tree.

## The option (written before the renewal above; WATCHER and the loop now pass it)

- **The option:** `prediction_generator.py --strict-inputs on|off`, default `off` (`prediction_generator.py:1969-1970` with the package). It takes effect only with `survivor_source` `scored` (`:2099`); `on` with any other source prints a warning and runs without the checks (`:2100-2102`).
- **Nothing passes it.** No program, manifest or setting of the repository names it outside `prediction_generator.py` and the tests (`/bin/grep -rn 'strict-inputs\|strict_inputs' --include=*.py --include=*.json --include=*.sh`, without `tests/`: only `prediction_generator.py`). WATCHER runs Step 6 from `agent_manifests/prediction.json`, which does not name it and is hand-landed.
- **With it off** Step 6 does what it does on main: l108a, 92 of 92 cases with the option left out and 92 of 92 with `off` (exit or exception, stdout, stderr, log, every written file); the builder, 13 of 13 each.
- **What turning it on would change, in scored mode:** the scored rows, the history and the model sidecar are each read once and hashed from the bytes parsed; the model (and a neural net's scaler) is loaded from a private copy written while it is hashed, in a `.step6-checkpoint-*` folder in the working folder that is removed after (`.gitignore:182`); the prediction file, the W2 record and the seal name those sums; a recorded sum that differs, or is there but malformed, refuses with exit 1 and moves the earlier prediction aside; a recorded model sum that is null or not text is refused where main scores (limit 1); a missing Step 5 model sum is allowed and said once in `agent_metadata.reasoning`; a missing training input takes main's count-only binding; several inputs on which main dies with a traceback get a named refusal and exit 1 (l108a section 2).

## Who built, attacked, reviewed and read it

- **Built:** Codex, in rounds lb50, lc50, lf50, lh50 (cx-lh50, the package Gemini read) and cx-lm50 (the last round; base `8b4c015`). READYs of all five are among the inputs; READY_lm50 lands as a record.
- **Attacked:** Claude agent l081a, on cx-lh50 (`d563a51`): BREAK 0, GAP 4, NIT 3.
- **Reviewed:** Gemini in Beta's place, X-M1-ITEM50 R1, 2026-12-24 14:28 PST, on `ebb6f68` with cx-lh50: Q1 and Q3 NO OBJECTION; Q2 and Q5 SUGGESTION; Q4 OBJECTION (LIVE); Q6 NEEDS EVIDENCE. Not binding; it holds nothing. Approval quoted in the request: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"; that trial named items 25 and 52; **the advisor, not the owner, named item 50 for this route** (request, "Request" (b)).
- **Read:** Claude agent l108a, on cx-lm50 (`8b4c015`): BREAK 0, GAP 2, NIT 3, "Land it: **yes**".
- **Nobody has run a test on `c72540e`** with the package. The landing proof (`PROOF_LIST_i50.md`) is the first.

## What it does, in five sentences

1. Step 6 gains an option, `--strict-inputs`, that is off unless asked for, and nothing asks for it.
2. With it on, in scored mode, Step 6 reads each of its input files once and takes each sum from the very bytes it then uses.
3. The model is loaded from a private copy written while it is hashed, so the model sum names the bytes that were loaded, even if the public file changes during the run.
4. The prediction file, the W2 record and the seal name those sums, and a recorded sum that does not match the bytes stops the run with exit 1.
5. With it off, Step 6 behaves as it does on main, byte for byte in 92 of 92 measured cases.

## Stated limits, one sentence each

1. **GAP 1 (l108a), whole:** "A null or non-text model sum | GAP | Main ignores such a sum and scores; strict mode refuses (`prediction_generator.py:652-655`). Five made-up shapes: null, number, list, object, true. The tests expect the refusal. Step 5 always writes a computed sum (`training_diagnostics.py:218,234`, read)." In plain words: with the option on, a recorded model sum that is there but null or not text is refused where main scores; Step 5 always writes a sum.
2. **GAP 2 (l108a), whole:** "Two new faults are not caught by the item 50 file | GAP | N08: the new sentence also written with the option off. N20: a refused scored file leaves the earlier prediction in place. The code is right today (section 6 and the matrix)."
3. **NIT 1 (l108a), whole:** "A sum that is there but malformed is called missing | NIT | For a cut or non-hex sum the refusal says "model sidecar requires step5_identity.checkpoint_sha256"; main's text shows both sums."
4. **NIT 2 (l108a), whole:** "The missing sum is said in one place only | NIT | It is in the prediction file and its archive copy, not on stderr, in the log or in the seal."
5. **l081a GAP 3, whole:** "The second generator from one configuration object is not strict | GAP | It loads the right model, but from the public file and without the strict checks, and says nothing; `main()` never makes a second one." (l108a: not fixed, outside the round.)
6. **The six faults still not caught by the item 50 file** (l081a section 9; l108a section 10): P08, the success line names the private copy; P11, the copy goes to the system temp folder; P12, with the option off a failed model load is swallowed; P18, the last signal wins, not the first; P19, the `.gitignore` line removed; P20, a model file that cannot be found is not refused at once ("a later step should still refuse (read)").
7. **Gemini Q1.2:** the seal's settings do not record the `--config` file's sum (nor `require_feature_schema` or `models_dir`), and `--config` is opened twice when `--survivor-source` is left out (l108a: not fixed, outside the round).
8. **Gemini Q4.2:** with the option on, a sidecar with no feature schema is refused as "model checkpoint (…) could not be loaded", blaming the model file instead of the sidecar (l108a: not fixed, outside the round).
9. **Gemini Q1.1 (THEORETICAL):** the sum of the private copy is taken while it is written and not again after the model is loaded, and a neural net opens the copy twice, so a process of the same user that rewrites the private copy between those opens is not seen.
10. **l081a NIT 1:** a signal during the clean-up of a refusal is dropped; the run ends as the refusal (exit 1), and nothing is sealed.
11. **l081a NIT 2:** the old fault M2 of `test_1b_step6_nn_refusal.py` is now caught because the refusal has the wrong type, not because it was swallowed, so it proves less.
12. **Intersection mode is not covered** by the option; the A4 swap the to-do row keeps (a truncated checkpoint swapped between the two reads) was measured in intersection mode only.
13. **Signals:** where SIGTERM keeps its system default it was counted and not sent; a caller's own raising handler or SIGKILL can leave a `.step6-checkpoint-*` folder behind (`.gitignore` hides it).
14. **`ENC` and `G61`** are red on main and with the package (`PROOF_LIST_i50.md` lines 3, 4).
15. **No real run:** all evidence is made-up inputs and tiny CPU models; nothing here measures hit rate.

**The code places, opened on a `git archive c72540e` tree with the package applied:**

| Limit | Place cited | Reads so? |
|---|---|---|
| 1, GAP 1 | `prediction_generator.py:652-655` | **Yes**: `if strict_inputs and isinstance(_s5id, dict) and "checkpoint_sha256" in _s5id and not _b161_is_sha256(_want_pre): raise _CheckpointIdentityRefusal("model sidecar requires step5_identity.checkpoint_sha256")`; a key that is there with `None` is refused. The test expects it: `tests/test_item50a_step6_same_bytes.py:180` parametrizes `bad_sum` over `[None, 1, "not a sha256"]`. Step 5: `training_diagnostics.py:219` computes `ck_sha`, `:234` writes it (l108a cites `:218`, one line off) |
| 2, N08 | `prediction_generator.py:1403-1406` | **Yes**, and right today: the sentence is added only when `self._consumed_checkpoint[1] is not None`, which is set only under `if strict_inputs:` (`:729-730`); no test turns red if that guard is dropped |
| 2, N20 | `prediction_generator.py:2117-2133` | **Yes**, and right today: a scored file refused in strict mode goes to `_checkpoint_boundary_refusal` (`:2128`), which retires the earlier prediction (`:1460-1464`); no test of item 50 checks the retirement here |
| 3, NIT 1 | `prediction_generator.py:654-655` | **Yes**: the same text "requires" for a sum that is there but malformed |
| 4, NIT 2 | `prediction_generator.py:1406` | **Yes**: the sentence goes only into `reasoning`, written into the prediction file's `agent_metadata` |
| 5, l081a GAP 3 | `prediction_generator.py:500-501` | **Yes**: `sidecar_input = vars(config).pop("_step6_sidecar_input", None)`; `strict_inputs = sidecar_input is not None`, so a second generator from the same config object finds nothing and is not strict |
| 7, Q1.2 | `prediction_generator.py:1874-1888` (seal `settings`), `:2025`, `:2043`, `:242` | **Yes**: the settings hold `survivors_sha256`, `sidecar_sha256`, `pool_size`, `prng_type`, `mod`, `use_dual_sieve`, `schema_check`, no config sum; `_peek_config_survivor_source(args.config)` (`:2025`) and `PredictionConfig.from_json(args.config)` (`:2043`) both open `--config` |
| 8, Q4.2 | `prediction_generator.py:739`, `:757-765` | **Yes**: `raise ValueError("Feature schema required but not found in sidecar!")` sits inside the load `try`; with the option on, `except Exception` turns it into "model checkpoint (…) could not be loaded (ValueError: …)" |
| 9, Q1.1 | `prediction_generator.py:729-730`, `:720` | **Yes**: `self._consumed_checkpoint = (_pre_ck_path, private_sha)` keeps the sum from the copy; the scaler is read again from `private_path` (`:720`) after the model load |

## Gemini R1, point by point: what became of it

Gemini read cx-lh50. The round after it is cx-lm50; the read after that is l108a.

| Gemini point | Became | Round | Shown by |
|---|---|---|---|
| Finding 1: the request's prior record left out `CLAUDE.md` "Necessity before development" and `AGENTS.md` | **outside the code**; this READY's prior record quotes the `CLAUDE.md` section | s809a (documents) | this file, "What the owner asks" |
| Finding 2 / Q4.1 (LIVE): strict mode refuses a sidecar with no Step 5 model sum or no training input, which main accepts | **fixed** | cx-lm50, point 1 | `test_strict_optional_identity` (`tests/test_item50a_step6_same_bytes.py:195`), `test_strict_invalid_checkpoint_sum_refused` (`:181`); l108a section 2, 25 of 25 real models accepted as on main; faults N02, N03, N10 caught. What is left is limit 1 |
| Finding 3 / Q6 (NEEDS EVIDENCE): no landing proof on the base | **outside the package**; answered by the landing proof | the finisher | `PROOF_LIST_i50.md` (not run here); l108a section 7 ran part on `8b4c015` |
| Finding 4 / Q1.2: seal lacks the `--config` sum; config read twice | **limit** | not fixed (l108a section 1) | limit 7 |
| Finding 5 / Q2: no test with a model over 1 MiB; P15, P16 not caught | **fixed** | cx-lm50, point 2 | `test_multichunk_checkpoint_copy` (`:472`); P15 and P16 red (READY_lm50, planted faults; l108a section 1) |
| Finding 6 / Q4.2: missing schema blamed on the model file | **limit** | not fixed (l108a section 1) | limit 8 |
| Finding 7 / Q5 (GAP 1 of l081a): SIGTERM handler left after a second Ctrl-C | **fixed** | cx-lm50, point 3 | `test_second_sigint_between_handler_restorations` (`:481`); fault N01 caught; l108a 0 of 1,550 signal cases |
| Finding 7 / Q5 (NIT 1 of l081a): a signal during a refusal's clean-up is dropped | **limit** | not fixed (l108a section 1) | limit 10 |
| Finding 7 / Q5: drop the signal deferral altogether | **outside, not taken**: the package lands as built; l108a section 12 calls that hunk not needed for the sums but a clean-up after an interrupt | — | — |
| Finding 8 / Q3 (GAP 3 and NIT 2 of l081a) | **limit** | not fixed (l108a section 1) | limits 5 and 11 |
| Finding 9 / Q1.1 (THEORETICAL): private copy not hashed again after load; NN opens it twice | **limit** | not fixed | limit 9; l108a section 4 measured 688 swaps of the four public files, 0 sums of other bytes (the private copy itself was not swapped) |
| Q4.3: pre-existing exits (seal refusal exit 5, `--schema-check fail`) leave the earlier prediction in place | **outside**: as on main, "known status" in the review | — | — |

## The to-do

The row that holds item 50 is found by search (`Step 6 re-reads`, `:221`), so no new row B233 is made. `todo_edit.diff` (on `c72540e` only) does three things:
1. adds this set's top line ("at this commit", the model's form for the landing hash), and turns item 41's top line into "at `c72540e`";
2. fills `c72540e` into row B203 ("M1 item 41 LANDED `c72540e`");
3. adds to row `:221`, after "This row stays OPEN (Beta X-HASH-POLICY R2 Q8: keep A4 with this row).", a bracket "[2026-12-24: M1 item 50 LANDED this commit, …]": the option, its place and its default, **off as shipped**, what it does on, who built, attacked, reviewed and read, the limits, and what must be true before it goes on. The row stays OPEN.

**Before the option goes on** (as the bracket says): the landing proof green on the landed commit; the owner's choice on limit 1; a caller on the counted route that passes it (WATCHER's `agent_manifests/prediction.json`, hand-landed); and the limits above fixed or stated for that route.

## Landing order and what to check first

Landings that may come first: round A (B109, item 34), item 9, B196, item 24, item 54, item 27, item 6 (its first package is already in the base, `36c0a3b`). None of their packages was given. Before this one lands, on the main of that moment (`M`):

1. **Code lines.** `git diff --stat c72540e M -- .gitignore models/model_factory.py prediction_generator.py tests/test_1b_step6_nn_refusal.py tests/test_grading_link.py tests/test_hash_policy_b1_b6.py tests/test_item50a_step6_same_bytes.py training_diagnostics.py meta_prediction_optimizer_anti_overfit.py agent_manifests/prediction.json` empty means no line the package changes or the limits cite moved. Then, on a fresh `git archive M` tree after `git init`: `git apply --check -v --whitespace=error-all package_i50_land.diff` must pass, and the seven files must hash as above.
2. **What may touch the same files (read from `docs/` on main only):** round A changes `agents/watcher_agent.py` and `tests/test_watcher_b109_loopback.py`, maybe `tests/test_why_report_flags.py` (core, line 33) (`docs/drafts/m1_item45_landing_set_s799a/READY_i45_land.md:216`); B196 changes Step 5's compare handoff in `meta_prediction_optimizer_anti_overfit.py` (row B196): not a package file, but `ENC`'s text with the package counts Step 5's `json.load` calls, so it may change, and Step 5 changing calls for `land_defaults` in that landing; items 9, 24, 27 and 54 have no record on main naming their files (handoff `:64-65`, `:95`, `:121` name only the work). **Not seen:** every one of these packages.
3. **The to-do.** `git apply --check todo_edit.diff` fails once any earlier landing rewrites the top line (each does). Then redo by hand: the earlier landing's "at this commit" becomes "at `<its sha>`", fill its landing hash in its row, and add this set's top line and the row `:221` bracket unchanged. `git diff c72540e M -- docs/TODO_CONSOLIDATED.md | grep -E '^[-+]\| — / not placed \[track A; lane -\] \| Step 6 re-reads'` empty means the row itself is untouched. If B203's hash was already filled, drop that hunk.
4. **The Gemini ledger.** `exchange/gemini_ledger_i50.diff` was built again on `c72540e` (the given one expects the X-M1-ITEM19 line last and fails on `c72540e`, where X-M1-ITEM7, X-M1-ITEM45 and X-M1-ITEM41 follow it); its `+` line is byte for byte the given one. If another Gemini line lands first, add the X-M1-ITEM50 line, byte for byte, as the new last line; the file's sha256 then differs from `landing_paths.txt` and is recorded at landing.

## Open

- The Gemini request (`:54-58`) names `package_lh50.diff` and `READY_lh50.md` in `docs/drafts/item50_gemini_r1_20261224/`; only `ATTACK_l081a.md` lands there. `READY_lh50.md` was given (same sha256 `1a2209e9…`), `package_lh50.diff` was not. The lead decides whether to add them.
- The proof list's G group (`.gitignore`) and the three files named "not run" are the lead's call.

## READY

The package is ready to land on `c72540e` after the targeted proof in `PROOF_LIST_i50.md` (not run here), as one commit with the exchange inside it. Paths: `landing_paths.txt`. By the owner's hand (settings file). Base: `7fae296`. Proof and scratch folders: none. The option is on for WATCHER and the loop.

Nothing here measures hit rate.
