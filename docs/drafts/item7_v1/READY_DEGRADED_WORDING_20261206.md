# READY — DEGRADED text under 0 retries says what really happened (rows R1-4 / R1-8) — s109m, 2026-12-06

Work folder: `/home/michael/tfm_worktrees/s109m` (clone of `/home/michael/distributed_prng_analysis`, `--shared`, HEAD `1637ebe`), s109k's full set laid on top.
Kind: build. Nothing committed, nothing pushed, no GPU, no LLM, no pipeline run. Tests use a fake notifier (no real Telegram).

## Prior record

| Item | Record | Label |
|---|---|---|
| WATCHER Telegram texts must say what really happened | `logs/e2e_session/TODO_ROWS_PENDING_20261205.md:8` (row R1-4, owner 20:20; file sha256 `22ef441c…`) | ALREADY DECIDED; this change carries part of it out |
| `max_training_retries` = 0; a health flag must not stop the run | `logs/e2e_session/OWNER_RULING_step5_retries_0_20261205.txt` (owner 22:19, 22:22; sha256 `dc01dd47…`); row R1-8 `TODO_ROWS_PENDING_20261205.md:18` | ALREADY DECIDED; not changed here |
| The three wrong parts of the text under 0, and the proposed wording | s109k report `READY_RETRIES_ZERO_R18_20261205.md`, section "The Telegram text sent under 0" | ALREADY RECORDED; this change applies it |
| Lead accepted s109k's wording | task brief for s109m only | UNVERIFIED — no file under `logs/e2e_session/` records it (`grep -rl -i 'degraded wording\|retries are off'`: no hit) |
| s109h regenerated s109b's patch file once for the same reason | `../s109h/docs/drafts/item7_v1/READY_DISPATCH_NOLLM_NOTIFY_20261205.md:77,159` | precedent for the one deviation below |

## Laying s109k's set (sha256 checked)

- s109k's 21 listed files with a sha256: `sha256sum -c` in `../s109k` **21 OK**, copied, `sha256sum -c` again in this folder **21 OK**.
- The 26 fixtures under `tests/fixtures/run06r1b_20261205/`: checked against the 26 sha256 lines in s109b's report (`READY_WATCHER_FIXES_R14_R15_R17_B21_20261205.md`, the lines starting with a 64-hex hash): **26 OK** in `../s109k` and **26 OK** here.
- s109k's own report copied: sha256 `7e1f7be8…` both sides.
- `git status --short --ignored` in `../s109k` (without `tmp/` and `__pycache__`) lists the same files as this folder. Nothing else was changed in s109k.

## The change

Only `agents/watcher_agent.py` (sha256 `5af140fc…` → `b9e08e4b…`). Delta over s109k: `docs/drafts/item7_v1/S109M_delta_over_s109k_watcher_agent.diff`.

1. `agents/watcher_agent.py:3225-3237` `_health_why`: a new keyword `retries_off: bool = False`. When it is true **and** the health action is `RETRY`, the health line ends `action RETRY (WATCHER retries are off)`. The default is false, so the other three callers (retry text `:3712`, skip text `:3765`, step-pass text `:3254`) are unchanged.
2. `agents/watcher_agent.py:3744-3758`, the "exhausted" branch: `_retries_off = _max_retries == 0` (`:3745`). Under 0:
   - first Why line: `no retry: max_training_retries is 0 in watcher_policies.json (owner ruling 2026-12-05, row R1-8: a retry re-runs Step 5 with the same settings)` (`:3748-3750`);
   - `Changed: nothing (retries are off)` (`:3753`);
   - `_health_why(..., retries_off=_retries_off)` (`:3752`);
   - `Next:` unchanged (`:3757-3758`).
   With more than 0, each piece is the old expression, so the text is byte-identical (tested below).

The log line `Max training retries (0) exhausted -- proceeding to Step 6` (`:3740`) is a log, not a Telegram text; not changed. Not touched: `watcher_policies.json`, `agents/watcher_dispatch.py`.

Wording note: the brief says `"Changed:" says nothing (retries are off)`; I read that as s109k's proposed `Changed: nothing (retries are off)` (s109k report, "Proposed wording"). If the lead wanted the line left out entirely, that is a one-line change (question 1).

## The text under 0 — before and after (exact, from the test; run folder `run_r18_s109k`, fixture values)

Before (s109k's set):

```
[WATCHER][DEGRADED] run run_r18_s109k
Step 5: Anti-Overfit Training
Why:
- all 0 health retries used; the check still fails
- Step 5 itself finished (exit 0) run id s5-r18-1; the WATCHER training health check graded model neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY
- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12
- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) — severe overfitting
Changed: no further change. Last retry: none
Next: proceeding to Step 6 with this Step 5 model (best effort); confidence REDUCED
```

After:

```
[WATCHER][DEGRADED] run run_r18_s109k
Step 5: Anti-Overfit Training
Why:
- no retry: max_training_retries is 0 in watcher_policies.json (owner ruling 2026-12-05, row R1-8: a retry re-runs Step 5 with the same settings)
- Step 5 itself finished (exit 0) run id s5-r18-1; the WATCHER training health check graded model neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY (WATCHER retries are off)
- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12
- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) — severe overfitting
Changed: nothing (retries are off)
Next: proceeding to Step 6 with this Step 5 model (best effort); confidence REDUCED
```

All three wrong parts s109k found are gone. Step 6's own pass text still follows when Step 6 passes (unchanged; s109k report).

## Tests

`tests/test_watcher_retries_zero_r18.py` extended (374 → 497 lines, sha256 `91e5399d…`; delta `docs/drafts/item7_v1/S109M_delta_over_s109k_test_watcher_retries_zero_r18.diff`). Same driver as s109k (real `run_pipeline`, real policy reader; fakes only for steps, LLM, health check and the Telegram send).

| Test | Asserts |
|---|---|
| `test_zero_text_exact` (`:339`) | under 0 the one Step 5 text equals `EXPECTED_ZERO_TEXT` (`:298`) byte for byte, and holds none of "all 0 health retries used", "the check still fails", "no further change", "Last retry" |
| `test_text_unchanged_against_golden[...]` (`:343`), 4 cases | the Step 5 texts and steps equal `GOLDEN_BEFORE` (`:271`) for: 1 retry CRITICAL twice (retry + exhausted text); 1 retry CRITICAL then healthy (retry + OK text); 2 retries CRITICAL three times (retry 1/2, retry 2/2, exhausted text); skip text under 0 |
| `test_golden_is_the_pre_edit_text` (`:350`) | guard: the golden still holds the old "all 1/all 2 … still fails" and "no further change. Last retry:" wording and no "retries are off" |
| `test_unmutated_copy_passes_same_checks` | now also runs the two new checks on the exec'd unmutated copy |
| `test_mutant_killed[M11…M18]` | below |

How the golden was taken: `tmp/capture_golden.py` (throwaway, not shipped) drove the same scenarios on s109k's `watcher_agent.py` (sha256 `5af140fc…`) **before** the edit; two runs gave the same output (`tmp/golden_before_a.json` and `_b.json`, both sha256 `a86096fc…`). The literal in the test was generated from that file and checked equal to it. After the edit the same script gives SAME for all four golden cases and DIFF only for the 0 case.

New mutants (exact text replacements in an in-memory copy, as s109k's). Reason each failed (throwaway `tmp/why_killed.py`):

| Mutant | Change | Check | Failed with |
|---|---|---|---|
| M11 | first Why line back to old under 0 (`if _retries_off` → `if False`, `:3750`) | zero text | AssertionError: text has "all 0 health retries used" |
| M12 | `Changed:` back to old under 0 (`:3753`) | zero text | AssertionError: text differs |
| M13 | health-line note dropped (`:3752` calls without `retries_off`) | zero text | AssertionError: text differs |
| M14 | ruling reason dropped from the first line (`:3748-3750`) | zero text | AssertionError: "…is 0 in watcher_policies.json" without the reason |
| M15 | `_retries_off = True` (new text under every count) | golden | AssertionError at case `1_crit_crit` |
| M16 | `_retries_off = _max_retries <= 1` | golden | AssertionError at case `1_crit_crit` |
| M17 | note on every RETRY line (`retries_off and` removed, `:3237`) | golden | AssertionError at case `1_crit_crit` (retry text) |
| M18 | note condition `retries_off or action == SKIP_MODEL` | golden | AssertionError at case `0_skip` |

s109k's M6 (exhausted branch sends no text) kept its meaning; its pattern now starts at the new first line `(["no retry:` because the old line it matched changed. Also checked: s109k's unedited source **fails** `check_zero_text` (old text) and **passes** `check_golden`.

s109b's and s109h's mutant runners were not run (as in s109k). Static check instead: every one of their mutant patterns (18 and 16 string pairs, read with `ast`) occurs as often in my `watcher_agent.py` as in s109k's — no count changed.

### Suites, before (s109k's set) and after (my set)

venv `~/venvs/torch`, `TMPDIR` and `--basetemp` under `tmp/` in the work folder; at most 2 lanes at once. Logs: `tmp/logs/before_*.log`, `tmp/logs/after_*.log`, `tmp/logs/after2_laneA.log`, `tmp/after3_laneB.log`.

| Suite | Before | After |
|---|---|---|
| Lane A: `test_watcher_fixes_r14_r15_r17_b21`, `test_watcher_dispatch_nollm_notify`, `test_why_report_flags`, `test_watcher_applied_record` | 144 passed | first run **1 failed** 143 passed; after the patch regeneration below: **144 passed** |
| Lane B: `test_ch14_diag_wave1`, `_wave2`, `test_benching_switch`, `test_g2_grade_scope_fix`, `test_ch14_diag_land_defaults`, `test_switch_check` | 142 passed | first run **1 failed** 141 passed (my fault, below); rerun alone: **142 passed** |
| `tests/test_watcher_safety_repairs.py` | 21/21 PASS, sentinel PASS | 21/21 PASS, sentinel PASS |
| `tests/test_watcher_followup_repairs.py` | 17/17 PASS, sentinel PASS | 17/17 PASS, sentinel PASS |
| `tests/test_watcher_retries_zero_r18.py` | 18 passed | 32 passed |

The two first-run failures:

1. `test_why_report_flags.py::test_argv_builders_unchanged` → `StopIteration` at `tests/test_why_report_flags.py:541`. That test reverse-applies the hunks of `docs/drafts/item7_v1/S109B_WATCHER_FIXES_watcher_agent.patch` (`:513`, `:517-542`) to `watcher_agent.py`. s109b added the very lines I was asked to change, so s109k's copy of the patch no longer matches the file and **this test cannot pass with that patch kept as it is**. I regenerated the patch the way s109h did (`git diff 1637ebe -- agents/watcher_agent.py`); that command on s109k's folder gives exactly s109k's copy (`55dfb4df…`), so the method is the same. New patch `597d9363…`; its only differences from s109k's are my lines, the `index` line and four hunk offsets. Only reader: `tests/test_why_report_flags.py` (`grep -rl S109B_WATCHER_FIXES tests/`). **This departs from "copy the patches as they are"** (question 2).
2. `test_benching_switch.py::test_zz_nothing_written_outside_basetemp` listed files under `tmp/after2/bA/…`: my own lane A re-run wrote there while lane B's isolation guard was watching the folder. Rerun of lane B alone with nothing else writing: 142 passed.

Nothing left running (`ps`: no pytest from this folder).

## Files to land (final versions; sha256 in this folder)

| File | sha256 | From |
|---|---|---|
| `agents/watcher_dispatch.py` | `3a6fbc4dc4f0c5d0305e7ac0880153064c04dbdb3cea8989a32e5b126f633a91` | s109h, unchanged |
| `agents/watcher_agent.py` | `b9e08e4bac3a3a8dd22f275ba1b465912c92ac8e30368fbe937e844d61c41669` | **s109m** (s109k's `5af140fc…` + the change above) |
| `watcher_policies.json` | `520be288e135f0f4a0df2ac44f1c1faddcce56c67ad83320bd1dee34f609b37c` | s109k, unchanged (tracked although `*.json` is ignored) |
| `tests/test_watcher_retries_zero_r18.py` | `91e5399d17ffdadd0dda76f14170d3bffd28a654c4c89352f24117997c789853` | **s109m** (s109k's `84355dab…` extended) |
| `tests/test_watcher_fixes_r14_r15_r17_b21.py` | `8b3c806809e2d2ee701d4a7a77c0d65c0ff02853122f1f4e9fee2e6f0368fce2` | s109h, unchanged |
| `tests/s109b_watcher_fixes_mutants.py` | `86041a86d79f5178d713f4d03000515c0ff0323c52a693ab667f977a33713cdc` | s109b, unchanged |
| `tests/test_why_report_flags.py` | `d4268148186ff0e166c00d0e729a7e5ccf27e62eb9ee1f86163744de733d165a` | s109h, unchanged |
| `tests/test_watcher_applied_record.py` | `43c6aba0a36eaf9614ed52021f5d5a438c36e460888c3075c0060f61404b001a` | s109h, unchanged |
| `tests/test_watcher_dispatch_nollm_notify.py` | `f0b6caf5c4f358318a8c45c113fe1a6e640d1941291e82d0d262d53faee2b3ae` | s109h, unchanged |
| `tests/s109h_dispatch_nollm_notify_mutants.py` | `481648ebf57d5a435a889d72baa89d9d34b154b57bcd7e4ad4ab0edef52a7f0d` | s109h, unchanged |
| `tests/fixtures/run06r1b_20261205/` (26 files) | as listed in s109b's report; `sha256sum -c` 26 OK | s109b, unchanged |
| `docs/drafts/item7_v1/S109B_WATCHER_FIXES_watcher_agent.patch` | `597d93631ba976536c3418b0373b10acabb6fce7a55843cbfbd0ff4515e5847a` | **regenerated by s109m** (`git diff 1637ebe -- agents/watcher_agent.py`; s109k's was `55dfb4df…`); read by `test_why_report_flags.py` |
| `docs/drafts/item7_v1/S109B_PROPOSED_test_why_report_flags.diff` | `939507a0d8561bbdd9c86fec335f3467c4159a82c0639d7dac531a5355e221dd` | s109b, unchanged |
| `docs/drafts/item7_v1/S109B_PROPOSED_test_watcher_applied_record.diff` | `f257adea078da016a5eb406acf32cd6a51ae284fb356dd13137d8d221e7ff66b` | s109b, unchanged |
| `docs/drafts/item7_v1/READY_WATCHER_FIXES_R14_R15_R17_B21_20261205.md` | `68b356c03ab42ab34a0b9554499621f75320745c65dc6ab169d404248cec5a8a` | s109b report, unchanged |
| `docs/drafts/item7_v1/S109H_watcher_dispatch.patch` | `92477c84732434fefb19ad2fbab35e65c631e661a6b94823b7088a4c056dd6e4` | s109h, unchanged |
| `docs/drafts/item7_v1/S109H_delta_over_s109b_watcher_agent.diff` | `fbdd1ef10825ca5e89652ffa887dde9671cb3f463900db8506d939734920072c` | s109h, unchanged (describes s109h's step, not the final file) |
| `docs/drafts/item7_v1/S109H_delta_over_s109b_watcher_policies.diff` | `3e981548dbe80d1c6b2c398a07a7b771f66b9e424de1a6c7605c83d94b6f1bc9` | s109h, unchanged |
| `docs/drafts/item7_v1/S109H_EDIT_s109b_test_watcher_fixes.diff` | `4ed7daf05e42b4a90e30c283a8c18d21e771f8de7d302363974c75613a533f9b` | s109h, unchanged |
| `docs/drafts/item7_v1/S109H_mutants_s109h.json.txt` | `95cadf710ee414880997c5afe34b53e942be0a399cba939f1f6d52cf7d23a3e6` | s109h, unchanged (`*.json` ignored: needs `git add -f`) |
| `docs/drafts/item7_v1/S109H_mutants_s109b_rerun.json.txt` | `cc8118a39ec03d1b5f5bfc3d8d9f012bbb707d43ddac9a65377549687c9e1b58` | s109h, unchanged (same) |
| `docs/drafts/item7_v1/READY_DISPATCH_NOLLM_NOTIFY_20261205.md` | `0fcfa2f45d0cf2321e6eaa26664d219163b028c1a80354e00c3a2abbad9d1179` | s109h report, unchanged |
| `docs/drafts/item7_v1/READY_RETRIES_ZERO_R18_20261205.md` | `7e1f7be89b7e6af6701c892a43e890554c56ae9108ef28b388b0b2c85c445582` | s109k report, unchanged |
| `docs/drafts/item7_v1/S109M_delta_over_s109k_watcher_agent.diff` | `9fbfbb2ece478008adcccd4e6237faad355d347b546c6c7ab4f9b9dbc68a9141` | **s109m, new** (review aid) |
| `docs/drafts/item7_v1/S109M_delta_over_s109k_test_watcher_retries_zero_r18.diff` | `6f6a550dce1d6b1531aeff4ebe9da44b1cfe7941efaffd67f61d3a8cefefd00d` | **s109m, new** (review aid) |
| `docs/drafts/item7_v1/READY_DEGRADED_WORDING_20261206.md` | (this file) | s109m report |

After my edits, the 18 listed files I did not change still match s109k's sha256 (checked with `sha256sum` against the list), and the 26 fixtures still check OK. The whole set must land together.

## Proposed row text (for `docs/TODO_CONSOLIDATED.md`; not edited)

Addition to the R1-8 row text s109k proposed, replacing its "DEGRADED wording under 0 (s109k report)" under "Still open":

> … DEGRADED wording under 0 done in s109m: the Step 5 text now says "no retry: max_training_retries is 0 in watcher_policies.json (owner ruling 2026-12-05, row R1-8 …)", "action RETRY (WATCHER retries are off)" and "Changed: nothing (retries are off)"; text under 1 and 2 retries unchanged (golden test, `tests/test_watcher_retries_zero_r18.py`).

## UNVERIFIED

- The lead's acceptance of the wording: given in the task brief only; no file records it.
- Texts on a real run: all texts above come from fakes with fixture values (no pipeline run allowed). The Chapter 13 relearn and `watcher_dispatch` paths reach the same block through `run_pipeline` (s109k); not driven here.
- A negative `max_retries` (not a valid setting) still gets the old text ("all -1 health retries used"); not tested.

## Questions

1. `Changed: nothing (retries are off)` — is that the wording you meant, or should the `Changed:` line be left out under 0?
2. I regenerated `S109B_WATCHER_FIXES_watcher_agent.patch` (as s109h did) because `test_why_report_flags.py` reads it and fails with s109k's copy. Accept this, or keep s109k's copy and change that test instead (not mine)?
3. Should a value below 0 also count as "retries are off" (`_max_retries <= 0`)? Today it is not a valid setting; I kept the brief's "when the count is 0".
