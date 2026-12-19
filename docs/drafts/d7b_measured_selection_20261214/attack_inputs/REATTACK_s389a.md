# REATTACK s389a: d7b fix round 1 (Codex), with live recording on the Kamrui

Role: Team Alpha ATTACK agent. I wrote none of this package. Nothing was committed or pushed. No ssh, scp or rsync was used. The run was CPU only. VM101, Zeus, SER8 and the rigs were not touched, and no real proof was run. Host: `kamrui`, strace 5.16, `yama/ptrace_scope` 1, 16 cores, Python 3.10.12 from `~/venvs/torch` (system `python3` has no pytest).

## Prior record

1. **Searches run.**
   - `grep -n -i -E 'live|record|four|suite'` over `attack_inputs/ATTACK_s387a.md`.
   - `grep -n -i -E '13:21|new test|14:35|14:44|13:48|attack_'` over `DESIGN_d7b.md`.
   - Read in full: `READY_cx_d7b_fix1.md` and `cx_d7b_fix1_brief.md`.
   - `grep -rnE '^\s*(from|import) test_\w+'` over `tests/` in a b1dee15 clone. This tested whether test-named modules are used as helpers. They are, in 5 files; see B6b.
   - `grep -n '^| \`' docs/PROOF_CORE_LIST.md`.
   - I did not repeat the catalog, TB_RULING, PROPOSAL, CHAPTER, AUDIT, TODO, BACKLOG, LEADS or exchange searches. Codex's prior record (`READY_cx_d7b_fix1.md` "Prior record", 23 matching files) and s387a's (`ATTACK_s387a.md:5-24`) cover the same subject. This is a re-attack of one package round.
2. **Documents that already decide or record the subject:**
   - `ATTACK_s387a.md` (B1-B6, G1-G5).
   - `READY_cx_d7b_fix1.md` (the fixes).
   - `cx_d7b_fix1_brief.md` (owner 14:35 and 14:44, verbatim).
   - `DESIGN_d7b.md:40` (owner 14:15: an added Python path is FULL).
   - `docs/TODO_CONSOLIDATED.md:173` (registry red).
   - `docs/drafts/step5_b94_20261210/READY_s253a.md:102` (benching red).
3. **Labels.**
   - B1-B6, B2-B5 and G4-G5 re-tests: **ALREADY RECORDED** (s387a, owner 14:35 and 14:44). This report gives their status.
   - B6b (test-named helper shadow): **NEW**. Deciding between the new-test exception and B6 is the owner's call.
   - GAP-G4env (benching message tied to the `/mnt` mount): **NEW** as a live measurement.
   - GAP-2 (a package that fixes a listed red fails its proof): **NEW**.
   - GAP-3 (directory enumeration): **NEW**, low.
4. **Not searched:** the host outside the worktree and scratch, SER8 archives, the private repository, and project files outside the repository. VM101's d2 logs were seen only through the supplied extracts.

## Hash check and build

| Check | Result |
|---|---|
| `sha256sum -c package_cx_d7b_fix1.diff.sha256` | 2/2 OK. Diff `54b5a358…7b24`, READY `f9802388…8a` |
| `git apply --check`, then `git apply`, at `b1dee158aa6b6729bf29e903028b273fc0d0cd87` (detached, this worktree) | clean, exit 0 |
| 24 payload SHA-256 values in the READY table, re-hashed after apply | 24/24 match |
| `attack_inputs/` in the package vs `~/d7b_fix1_inputs/attack_inputs/` | `diff -r` identical |
| `tests/attack_s387a/test_s387a_attacks.py` vs the attack input | identical (`cacfa140…`) |

Live runs used a standalone clone at `~/s389a_scratch/base` (b1dee15 plus the same diff, remote removed). For `todo_landing_check` only, the clone's `.gitignore` was restored to b1dee15. Otherwise that check reports `FAIL C1 … (.gitignore) differs from HEAD` because the package is applied but uncommitted. That is an artifact of the uncommitted scratch state, not of d7b. The other three suites do not read `.gitignore` as a dependency, so their sets are unaffected.

## Verdict in one paragraph

**Live recording of the four s387a suites:** with the package's own parser and no monkeypatch, 8/8 recordings are `complete` and 4/4 dependency sets are equal run to run. They are also equal to s387a's patched sets. B1a-d hold live. The four suites are `tests/test_switch_check.py`, `tests/test_registry_ll_register.py`, `tests/test_why_report_flags.py` and `scripts/todo_landing_check.py`.

**What else holds:** B2, B3, B6 (the `utils.py` case), G4 "list, not fix" and its normalisation, and G5 (44/44 mutants, equal to Codex's 44). s387a's 11 attack tests all pass here, including the live B1d.

**Two new BREAKs, each with a failing test under `tests/attack_s389a/`:**
- **B4b:** the listed admission_stall message lacks the `Fail: ` prefix that the battery always prints. Live, it never matches, so B5 cannot take effect.
- **B6b:** an added test-named helper that shadows an existing suite's import stays NARROW, and the broken suite is not run.

**Three GAPs:**
- **GAP-T:** the admission_stall script form times out under strace, and strace turns its G-SF-25 red.
- **GAP-G4env:** the benching entry matches only when the output folder is below a `/mnt` mount.
- **GAP-2:** a package that fixes a listed red fails its proof.

**One low-priority GAP:** GAP-3. A qualifying map is not reachable on this evidence. d7b narrows nothing, as READY states.

## Item table

| Item | Verdict | Concrete input and evidence | file:line |
|---|---|---|---|
| B1a `-yy` device rendering | **HELD (live)** | All 8 live traces contain `<char 1:3>>` renderings (33–151 rows each), and all 8 are `complete`. | `scripts/proof_record.py:28` |
| B1b `O_TMPFILE` | **HELD (live)** | All 6 pytest traces contain O_TMPFILE opens (2 each), and all are complete. The O_TMPFILE test is applied only to flags after the path literal, and an ordinary open of a `(deleted)` path still fails closed. | `proof_record.py:29,339-351` |
| B1c cwd open | **HELD (live)** | `openat(AT_FDCWD<root>, ".")` appears in `todo_landing_check` (1 per trace) and `test_switch_check` (19 per trace), and all of these traces are complete. As delivered at d7b, `todo_landing_check` was `ineligible` (s387a). | `proof_record.py:128-167` |
| B1 parity | **HELD** | All four live dependency sets are equal to s387a's monkeypatched sets (`live_kamrui_patched.json`), element for element. | live table |
| B1d end to end | **HELD (live)** | `test_break_b1d_…` ran with real strace here (not skipped). 11/11 passed. | `tests/attack_s387a/test_s387a_attacks.py` |
| B2 tracked and hashed | **HELD** | `git check-ignore -q --no-index scripts/proof_main_reds.json` exits 1 (not ignored; `.gitignore:45` `!/scripts/proof_main_reds.json`). Its hash is in `proof_identity["main_reds"]`. | `.gitignore:45`, `proof_record.py:669` |
| B3 stale registry entry | **HELD (live)** | `invoke` of `tests/test_registry_ll_register.py` here: red 9, failure tuple equal to the listed entry. This held in ordinary, kernel and kernel2, and in a BASE/NEW `run_pair`, where `compare` lists it under `main_reds`. | `scripts/proof_main_reds.json:5-19` |
| B4 admission_stall present | **present, but never matches: BREAK B4b (live)** | The entry is present: `G-SCOPE` / `added ['validate_skip_delivery'] removed []`, citing `ADMISSION_STALL_MAIN_RED.txt:4`. The real parsed message, BASE = NEW live, is `Fail: added ['validate_skip_delivery'] removed []`. See Findings. | `proof_main_reds.json:36-50` |
| B5 listed red does not block a map | **HELD in code and fixture. Not achievable live** | s387a `test_break_b5_…` passes: a listed script red plus an expected-empty pytest twin publishes a pin. Live, the twin cannot qualify, for two reasons: B4b (the listed text never matches), and GAP-T (the script form is not recordable under strace within 1800 s). The pytest twin itself recorded `complete` (empty, rc 5, 9 dependencies). | `proof_record.py:692-709` |
| B6 `tests/attack_old/utils.py` | **HELD** | Codex `test_attack_old_runs_when_new_helper_shadows_its_import` and s387a `test_break_b6_…` both pass. The added non-test helper gives FULL, and a measured read of an existing helper selects `test_old.py`. | `proof_select_measured.py:269-275,301-306` |
| **B6b** test-named helper shadow | **BREAK** | See Findings. `tests/attack_s389a/test_s389a_attacks.py` fails on the package. | `proof_select_measured.py:269-275,301-306` |
| G4 list, not fix | **HELD** | Both suites are listed. The diff touches neither `tests/test_registry_ll_register.py` nor `tests/test_benching_switch.py` (`grep '^diff --git'`, no hit). | `proof_main_reds.json:5-34` |
| G4 normalisation scope | **HELD, with NIT** | Only the invocation's copy root becomes `<copy>`, and only its pytest `--basetemp` becomes `<pytest-tmp>`. Codex's three lookalike cases still escalate (mount, suffix, sibling root). The NIT: `<pytest-tmp>` goes one step beyond "copy root only". It is copy-specific (the d2 lines differ only by `pt/BASE` vs `pt/NEW`), so I judge it within the owner's intent. That is for the owner to confirm. | `proof_record.py:513-523` |
| G4 different message escalates | **HELD (live)** | On the Kamrui, benching's live message differs from the listed d2 text (see GAP-G4env). `compare` returned `identical unlisted BASE/NEW red; notify owner` with an owner notice, which is correct. | `proof_select_measured.py:362-367` |
| G4 benching JUnit decode | **HELD (live)** | The decode regex matched real pytest JUnit output here. The decoded message was `AssertionError: git status failed in <pytest-tmp>/test_snapshot_detects_a_write0/fake_repo (rc=128): fatal: …\n`, BASE = NEW. | `proof_record.py:32-37,468-477` |
| **GAP-G4env** | **GAP** | The listed benching text matches only when the proof output folder is below a mount point at `/mnt`. See Findings. | `proof_main_reds.json:22-26` |
| G4 READY wording | **HELD** | `READY_cx_d7b_fix1.md:45`: "**d7b narrows nothing in real proofs.**" with live calibration, qualifying map and owner's yes pending. | |
| G5 mutant driver | **HELD** | `python3 tests/d7b_mutants_driver.py` was re-run byte for byte (`14fb53e4…`): exit 0, 44 rows. 44/44 mutated runs exited 1 with "1 failed", and 44/44 restored runs exited 0 with "1 passed". Of these, 32/32 are the original cases and 12/12 are new (33-44). The count equals Codex's 44. | `tests/d7b_mutants_driver.py` |
| **GAP-T** tracing cost and outcome change | **GAP (live, full force)** | admission_stall script form under strace: `timeout` at 1800 s, recorder `ineligible`, 3.6 GB trace, and G-SF-25 went **red** (aborted runs) where it is green unrecorded. See Findings. | `proof_record.py:607-608`, `proof_select_measured.py:396-417` |
| **GAP-2** fixing a listed red | **GAP** | BASE listed red and NEW pass give `BASE/NEW failures differ`, which is a full reason in FULL as well. See Findings. | `proof_select_measured.py:360` |
| GAP-3 directory reads | **GAP (low)** | A directory open is recorded with no dependency, so suites that enumerate directories are not tied to added files. Only new test files reach NARROW. No suite under `tests/` enumerates a test directory: the `grep` found `REPO.iterdir()` and run directories only. | `proof_record.py:170-195` |
| Host red `tests/test_step23_auto_proof.py` | not counted | Kamrui host red, per the brief. Not run. | |

## Live recording table (package code unmodified, no monkeypatch)

Method: s387a's `live.py` with the patch block removed (`s389a/live.py.txt`). Each run copies the base into a fresh `copy-*/repo` and calls `proof_record.invoke(recording=True)`. That uses the exact strace argv at `proof_record.py:607-608`, under `$HOME`. The four suites ran side by side.

| Suite | Outcome (ordinary / kernel / kernel2) | kernel status | kernel2 status | Deps (k / k2) | Processes | Sets equal run to run | Equal to s387a patched |
|---|---|---|---|---|---|---|---|
| `py tests/test_switch_check.py` | pass 15 ×3 | complete | complete | 3 / 3 | 144 / 144 | **yes** | yes |
| `py tests/test_registry_ll_register.py` | red 9 ×3 (listed failure) | complete | complete | 54 / 54 | 50 / 50 | **yes** | yes |
| `py tests/test_why_report_flags.py` | pass 32 ×3 | complete | complete | 62 / 62 | 44 / 44 | **yes** | yes |
| `sc scripts/todo_landing_check.py` | pass 1 ×3 | complete | complete | 4066 / 4066 | 112 / 112 | **yes** | yes |

That is 8 of 8 recordings complete and none `ineligible`. Full sets are in `s389a/live_kamrui_unpatched.json`.

## Admission_stall live (B4, B5)

Both forms ran through the package's own `invoke`, in the base clone, on 2026-12-15 (`s389a/b4b5_live.py.txt`, `s389a/b4_plain.py.txt`).

| Form and run | Outcome | Seconds | Recorder |
|---|---|---|---|
| `py` pytest form, kernel recorded | `empty`, count 0, rc 5 | 2 | `complete`, 9 dependencies |
| `sc` script form, unrecorded, BASE | `red`, count 15 (11 gates + 4 mutants), rc 1, one failure `("G-SCOPE", "Fail: added ['validate_skip_delivery'] removed []")` | 1970 | off |
| `sc` script form, unrecorded, NEW | identical to BASE | 1969 | off |
| `sc` script form, kernel recorded (BASE) | `timeout` | 1800 (limit) | `ineligible: invocation status timeout`; 3.6 GB `kernel.log` |

- **`compare` on the unrecorded BASE/NEW pair** (`s389a/b4_plain.log`): `full_reasons: ["…test_s172_admission_stall.py…: identical unlisted BASE/NEW red; notify owner"]`, `main_reds: []`, one owner notice.
- **`publish` with the recorded rows:** pin `None`.
- **Control:** the same live text against a scratch copy of the entry with `Fail: ` prepended gives `full_reasons: []` and `main_reds: 1`. The package file was not edited.
- **Traced gates up to the timeout** (unrecorded time in brackets):
  - G-ONE: 9 s (4 s)
  - G-SF-2: 102 s (42 s)
  - G-SF-4: 137 s (71 s)
  - **G-SF-25: FAIL, 1231 s (PASS, 562 s)**: `Fail: 20/20 runs failed: [(0, ["not committed (aborted, {'done': 56, 'cancelled': 44})", …`
  - G-CF-2: 59 s (39 s)
  - G-CF-4: 105 s (57 s)
  - The timeout came before G-CF-25 (284 s unrecorded) and G-RUN4 (728 s unrecorded).

## Findings

### B4b (BREAK, live): the listed admission_stall message lacks the `Fail: ` prefix the battery always prints

- **Where the text comes from.** The battery records every failed gate as `f"{type(e).__name__}: {e}"` (`tests/test_s172_admission_stall.py:113`). G-SCOPE raises `Fail` (`:78`). The `--- FAIL` block that d7b parses (`proof_record.py` default script parser) therefore carries `Fail: added ['validate_skip_delivery'] removed []` on every host, VM101 included.
- **Why the entry is wrong.** The entry (`scripts/proof_main_reds.json:43-44`) copies the owner record's summary line (`ADMISSION_STALL_MAIN_RED.txt:4`), which omits the class name. s387a's fixture (`tests/attack_s387a/test_s387a_attacks.py:25,129,132`) and mutant 38 (`tests/d7b_mutants_driver.py:68`) use the same unprefixed text, so every fixture agrees with itself and none matches the real output.
- **Consequence.**
  - Any proof that runs the script form escalates as an unlisted red with an owner notice.
  - Every main full proof is refused a map, because the script row is not `checked` and the expected-empty pytest twin depends on it (`proof_record.py:692-709`).
  - B4 and B5 are defeated in practice.
- **Fix direction.** List the exact parsed text after checking it against the d2 VM101 log line (`[FAIL] G-SCOPE (…): Fail: …` is expected). This needs the owner to accept that the class prefix is part of "its exact message".
- **Test:** `tests/attack_s389a/test_s389a_attacks.py::test_break_b4b_listed_admission_stall_message_matches_the_real_script_output`. It feeds the verbatim live output tail and fails as delivered.

### GAP-T (live, full force): the admission_stall script form cannot be recorded, and strace turns one of its gates red

- **How a map is built.** A main map needs a `complete` kernel recording of every inventory suite. Full proofs run every suite with `recording=True` (`proof_select_measured.py:498-499`).
- **Measured on the Kamrui.** The script form takes 1970 s unrecorded (d2: 2176 s and 2261 s). Under strace it hit the 1800 s limit at gate 8 of 11 with a 3.6 GB trace. Before that, the timing-sensitive G-SF-25 went **red**: 20/20 runs aborted with stripes cancelled, at 1231 s, against PASS in 562 s unrecorded.
- **Two effects.**
  - (a) With any proof timeout below roughly 2× the unrecorded time, this suite is `timeout`, so the map is not eligible.
  - (b) With a longer timeout, the recorded run can carry an extra red that the ordinary run does not have. That red is unlisted, so the map is again not eligible. In package FULL proofs it could also differ between BASE and NEW by timing alone.
- **Who decides.** `calibrate()` compares ordinary, audit and kernel outcomes (`:396-417`) and would report `outcome changed`. The design catches it, but a qualifying map is not reachable while this suite sits in the traced inventory as it is. The owner's options:
  - record this suite with a narrower syscall set;
  - exclude it from recording and treat it as always selected (always run);
  - raise its timeout and accept the timing exposure.

### B6b (BREAK): an added test-named helper that shadows an existing import keeps NARROW, and the broken suite is not run

- **What the fix does.** It closes B6 by file name. `new_test()` (`proof_select_measured.py:269-275`) still grants the new-test exception to any `tests/attack_*/test_*.py`. The selector takes that branch before any measurement (`:301-306`).
- **Repository precedent.** The repository already imports test-named modules as helpers:
  - `tests/attack_s304a/test_attack_s304a_run.py:15-16`
  - `tests/attack_s293a/test_s293a_attacks.py:16-18`
  - `tests/test_walk_forward_gate_a42d_s109r.py:21-23`
  - `tests/test_s172_admission_binding.py:84`
  - `tests/test_gate_fix_s312a_run.py:34`
- **Input** (`s389a/gap_probes.py.txt`, GAP-1, and the failing test):
  - BASE has `tests/test_shared_helper.py` (`VALUE = 1`).
  - BASE has `tests/attack_old/test_old.py`, which appends `tests/` to `sys.path` and runs `import test_shared_helper as H; assert H.VALUE == 1`.
  - NEW adds `tests/attack_old/test_shared_helper.py` (`VALUE = 2`, plus one test).
- **Measured.**
  - Selection is `NARROW` with only the new file and core.
  - `test_old.py` goes BASE `pass` to NEW `red` and is not selected.
  - The BASE kernel recording of `test_old.py` is `complete` with dependencies `tests/__init__.py`, `tests/attack_old/test_old.py` and `tests/test_shared_helper.py`. The ENOENT lookup of `tests/attack_old/test_shared_helper.py` is not a dependency, by construction, so no map can catch this.
- **Consequence.** The narrow proof passes, and a package that breaks an existing suite lands. This is the same harm as B6.
- **Owner call.** The new-test exception (owner 13:21) is satisfied to the letter, while B6 (owner 14:35) is defeated in substance. Options for the owner, flag-selectable:
  - (a) Give an added test-named file NARROW only if no BASE suite's recorded trace probed that path. This requires recording failed opens as negative dependencies.
  - (b) FULL for an added test file whose module name is already importable in BASE.
  - (c) Accept the gap.
- **Test:** `tests/attack_s389a/test_s389a_attacks.py::test_break_b6b_test_named_helper_that_shadows_an_existing_import_selects_that_suite`. It fails as delivered: rc 1, with the plan NARROW after the pass-to-red asserts held.

### GAP-G4env: the benching entry is tied to a `/mnt` mount boundary

- **What happens.** `test_snapshot_detects_a_write` runs `git status` in a fake repository under `--basetemp`. d7b puts `--basetemp` at `<output>/<phase>/<copy>/<digest>/pytest-tmp` (`proof_record.py:508`). The git error text depends on where that folder sits:
  - On VM101 d2 (`/mnt/scratch`), the text is the listed one: `(or any parent up to mount point /mnt)\nStopping at filesystem boundary …`.
  - Live on the Kamrui (`~`, ext4 at `/`), it is `fatal: not a git repository (or any of the parent directories): .git\n`. BASE and NEW are identical here, it is unlisted, and it escalates with an owner notice.
  - If the output folder is inside a git work tree, git succeeds and the test passes.
- **Consequence.** A main full proof publishes a map only if every red is listed (`proof_record.py:692-709`). It must therefore write its output below a `/mnt` mount, or the benching row blocks the map. On any other host or output location, every narrow proof escalates, because benching is a core suite.
- **Status.** The behaviour is correct under the owner's "exact message" rule. Where the d7b output folder lives is a launch-config requirement and is not written down in READY. Settle it at the owner-approved calibration run: record the output path's mount in the proof record, or list the message per host.

### GAP-2: a package that fixes a listed main red fails its proof

- **Input:** BASE `red` with the listed registry failure; NEW `pass` (count 9 both).
- **Measured:** `compare` gives `full_reasons: ["…test_registry_ll_register.py…: BASE/NEW failures differ"]`, `main_reds: []`.
- **Consequence.** The same reason recurs in FULL, so `runner` returns 1. The eventual package that fixes either listed core red, which the owner deferred under "list, not fix", will be reported as a failed proof, not as a pre-existing red that has been cleared.
- **Status.** The owner decides whether proof rule 2 should accept "listed in BASE, gone in NEW". Not filed as a BREAK, because no ruling covers it.

### GAP-3 (low): directory listings are not dependencies

- **What the code does.** An `openat` of a directory is checked and then dropped (`access_set`: `name` not tracked). An existing suite whose result depends on the contents of a test directory is not tied to a newly added test file there.
- **Measured exposure.** None in `tests/` today.

## Counts

| Run | Result |
|---|---|
| `tests/test_proof_select.py` | 287 passed, rc 0 |
| `tests/test_proof_record.py` | 18 passed, rc 0 |
| `tests/test_proof_select_measured.py` | 22 passed, rc 0 |
| `tests/attack_s387a/test_s387a_attacks.py` | **11 passed**, rc 0. That includes B1d live with ptrace; Codex reported 10 passed and 1 skipped. |
| `tests/d7b_mutants_driver.py` | rc 0, 44/44 (32 + 12), equal to Codex's 44 |
| `tests/attack_s389a/test_s389a_attacks.py` | 2 failed (B4b, B6b BREAKs), rc 1 |
| admission_stall live | script unrecorded: red 15, BASE = NEW, 1970 s; traced: timeout at 1800 s; pytest twin: complete |
| Live recordings | 8/8 complete, 4/4 sets equal run to run |

The suites ran in five parallel lanes with `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''`.

## Files written (sha256)

| File | SHA-256 |
|---|---|
| `tests/attack_s389a/test_s389a_attacks.py` | `cf9e88370354631debfde405af287067f1493d9ca02e92e9fcadf0dab51feb64` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/admission_traced_gates.txt` | `cd68d1783bd3da5db80a22822b81eda05b227a2474f7fe98f6ccfd065c300505` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/b4b5_live.log` | `7852df3d5cc1d63d22aef67e416d9bb24a8d418f7130c1abffcf214b0fe68e11` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/b4b5_live.py.txt` | `c64619e22919b7b7f66a21d78207259e44e9ba64b305d0f68562f59fcf43d19a` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/b4_plain.log` | `9ac27d9e0a82f7a1e8cbfe3f686c99ff9201cb1b034c53cf760b5c0375878a91` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/b4_plain.py.txt` | `4e40d640b0a6314161ff3a7251cf876e03ecd1f25f79d2f285506648030169e2` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/core_live_kamrui.log` | `2276b468f3873400496bf2214554f404725cc28f4ba2303b8d8985da24cca277` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/core_live.py.txt` | `a6369c1718cb9fbba6660aa9fc98c545f987f049d23febd671ceb69070eff47e` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/gap_probes.py.txt` | `acf649245e19304ceeaff65aeaf653b71ae59b571d08985dbcf55c0c2839402c` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/live_kamrui.log` | `d685818bbcd54c3045fbeb156ca1e9a63862dd042ab973412501020491c5a566` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/live_kamrui_unpatched.json` | `7e25971e733d40d040325486f663e1700e942be5733dc372d05e9cf973f7f5d5` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/live.py.txt` | `fae7a3356fdd5b7e1c82eb7c1025af5ff95a504aaa4335fe7e5b12e34282f980` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/mutants_rerun.log` | `4c4588c59077393a0c8a5a81f301cc900f57fa18905beb0709b50c1d7692f91e` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/t_attack387_rerun.log` | `015167c447ac902f45b32b525a3e4ffc5872de2c75031f7a25534ead8ec075f5` |
| `docs/drafts/d7b_measured_selection_20261214/s389a/t_attack389.log` | `2f5eef1786645bc46c501580b0590d000b4876c06576d9d332e9a9f967fcce23` |

This report's own hash is in `docs/drafts/d7b_measured_selection_20261214/SHA256SUMS_s389a`, together with all the files above (`sha256sum -c`).

Scratch outside the worktree: `~/s389a_scratch/` (base clone, live runs, probes) and `~/s389a_work/` (logs). They were left in place and are not part of the repository. Nothing was committed or pushed.
