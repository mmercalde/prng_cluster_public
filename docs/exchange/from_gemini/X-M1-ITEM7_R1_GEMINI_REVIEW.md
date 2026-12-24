# X-M1-ITEM7 · R1 · GEMINI REVIEW

Filed by `scripts/gemini_relay.py` from Gemini's answer, unedited below the line. Not binding; holds nothing (owner ruling, 2026-11-26).

- Reviewer: Gemini `gemini-4-hydrogen-xhigh`, Antigravity CLI, mode `plan`, read-only on a copy
- Date: 2026-12-24 10:17 PST
- Request: `docs/exchange/to_gemini/X-M1-ITEM7_R1_ALPHA_REVIEW_REQUEST_release_safe_preview.md` (sha256 `117a18a89a6b99c7e53efe62eba0f0fb34e1dd5d55b4501cd494d4b192fcdf93`)
- Copy reviewed: working tree at HEAD `16b1e35c5f96b47183c636a2ac045a73233a0820` with 12 uncommitted or untracked entries, 4703 files; left out: `docs/exchange/from_beta/`, `docs/exchange/from_gemini/`, `docs/exchange/LEDGER.md`, `docs/exchange/DEFERRED.md`, `docs/exchange/GEMINI_LEDGER.md`
- Owner approval (from the request): Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- Run: conversation `a87816bf-a47d-4df0-804f-ba038e23f7cf`, 568 s, tokens 460013, commands run 24, denied actions 0
- Copy changed during the run: no

---

### 1. Positions table

| Question | Position | Severity |
|---|---|---|
| Q1 | NO OBJECTION | — |
| Q2 | OBJECTION | THEORETICAL — no production Python caller invokes `generate_diagnostics(..., pre_release=True)` outside the CLI wrapper at `chapter_13_diagnostics.py:1508` today, though a direct Python caller receives raw exceptions carrying `frozen.path`, version names, digests, and file paths. |
| Q3 | OBJECTION | LIVE — on a multi-draw catch-up publication, a multi-arm ledger without `--sealed-arm`, or an `ABSTAINED` draw after ledger deletion, `chapter_13_diagnostics.py:1092-1104` prints the healthy JSON (`exit 0`) while `grade_sealed_ledger` emitted `ERROR_*` or counted nothing. |
| Q4 | SUGGESTION | — |
| Q5 | NO OBJECTION | — |
| Q6 | SUGGESTION | — |
| Q7 | NO OBJECTION | — |

---

### 2. Reasoning

#### Q1 — NO OBJECTION (`—`)
Every changed path is inactive unless the full option name (`--pre-release`, `--release-safe`, or `--predecessor`) or keyword-only flag (`quiet=True`, `pre_release=True`, `warn_torn=False`, `release_safe=True`, `predecessor_path=...`) is supplied:

- **`chapter_13_diagnostics.py`**:
  - `load_sealed_grading` (`chapter_13_diagnostics.py:222`) adds keyword-only `quiet: bool = False`. When `quiet=False`, `:250-255` takes `PC.load_rows(frozen.path)`. At `:263-269`, extracting `known = PC.OutcomeKnown(outcome_known_log)` immediately before `PC.grade_sealed_ledger(..., outcome_known=known, **({"warn_torn": False} if quiet else {}))` preserves exact evaluation order because `pubs`, `dirs`, and `due` were already evaluated before `:263` and Python evaluates call arguments left-to-right before call entry; kwargs unpack `{}` so `warn_torn` defaults to `True`.
  - `:336` initializes unused local `counted_ledger_unreadable = False`; `:363-366`, `:421-422`, `:438-440`, and `:450-452` print the exact same warnings when `not quiet`; `:415-417` is skipped when `not quiet`.
  - `generate_diagnostics` (`:1123`) adds `pre_release: bool = False`, and `:1135` skips `_pre_release_preview` when `False`. All callers in `chapter_13_diagnostics.py:1538` and `chapter_13_orchestrator.py:436` (using `self._diag_kwargs` at `chapter_13_orchestrator.py:200-212`) omit `pre_release`.
  - `_pre_release_requested` (`chapter_13_diagnostics.py:1404-1410`) checks `arg.partition("=")[0] == "--pre-release"`, and `:1493-1495` registers `--pre-release` only when `pre_release` is `True`. Thus argparse abbreviations (`--pre` -> `--predictions`) and `--help` are unchanged.
- **`chapter_13_orchestrator.py`**:
  - `:50-53` imports constants and parser helpers from `chapter_13_diagnostics.py` with no import-time side effects. `:1286-1287` uses `_pre_release_requested`, and `:1382`, `:1386` run only when `pre_release` is `True`.
- **`pool_contract.py`**:
  - `:1730` adds keyword-only `warn_torn=True` and `:1806` passes `warn=warn_torn` to `_read_grades_ex`; no caller passes it unless `quiet=True`.
- **`scripts/verify_dataset_publication.py`**:
  - `:84` adds named group `(?P<stamp>...)` to `_VERSION_ID_RE`, and `:793` adjusts `embedded = m.group(1)` to `m.group(2)` (grep shows no external caller inspects `_VERSION_ID_RE` groups).
  - `:604` defaults `unavailable=False` in `_Report.check`; `:703-715` keeps `public=False`, calls `_register_cli_paths`, and prints the ordinary banner; `:728-735`, `:826-840`, `:848`, `:866`, and `:970-976` take the existing `_read_json_boundary`, `_file_size_boundary`, and `_sha256_file_boundary` branches.
  - `:914-938` skips `R0` and `P6` when `release_safe=False` and `predecessor_path=None`, and moves alias checking into `_check_alias` (`:941-985`). Although `_check_alias` returns early on `A0` failures (`:949,952,957`), `integrity_failed = any(row[0] != "R0" for row in rep.failed)` (`:922`) sees the failed `A0` row and returns `("FAIL", rep)` at `:934-935`, identical to before.
  - `:1010-1023` sets `public` only on full `"--release-safe"` or `"--predecessor"` (before `=`), adding those flags only when `public` is `True` (`:1024-1028`), leaving `--help` and `--r`/`--p` behavior unchanged. (Note: passing `--` before `--pre-release` or `--predecessor` still selects the private parser, which exits `2` as before because none of these CLIs takes positional arguments, changing only stderr wording.)

#### Q2 — OBJECTION (`THEORETICAL — no production Python caller invokes generate_diagnostics(..., pre_release=True) outside the CLI wrapper at chapter_13_diagnostics.py:1508 today, though a direct Python caller receives raw exceptions carrying frozen.path, version names, digests, and file paths.`)
- **CLI paths (no leak, no writes)**:
  - `chapter_13_diagnostics.py:1498-1530`: `--pre-release` uses `_PreReleaseParser` (`:1399-1401`, exit `2`, `"INVALID DIAGNOSTICS ARGUMENTS\n"`), rejects non-`--dry-run` or non-`sealed` with `"GOVERNED GRADING UNAVAILABLE"` (`:1502-1504`), passes `write_grades=False, pre_release=True` (`:1508-1514`), maps `DatasetIdentityError`, `DatasetAuthorityError`, `FileNotFoundError`, `ValueError`, and `Exception` (`:1515-1528`) to five fixed ASCII phrases, and prints only fixed state/warning words (`:1064-1081`) or JSON with `RELEASE STATUS UNAVAILABLE`, `staged-<stamp>` (`utils/staged_label.py:29-37`), and `DATASET AND SEALED GRADING ONLY` (`:1099-1104`).
  - Under `load_sealed_grading(..., write_grades=False, quiet=True)` (`:213-460`), `:364,421,438,450` suppress stdout prints and `warn_torn=False` (`:269`) suppresses `pool_contract.py:1626` stderr warnings. Although `:428` (`OWNER NOTICE NOT WRITTEN`) lacks `if not quiet:`, `pool_contract.py:2012,2031` only populates `owner_notice_failures` when `write=True`, so `:428` cannot execute under `_pre_release_preview` (`:1090`). Zero files are written because `write=False` uses `nullcontext()` for locks (`pool_contract.py:1804,1886`), skips `if write:` (`:2031`), and `generate_diagnostics` returns at `:1138` before `save_diagnostics`.
  - `chapter_13_orchestrator.py:1286-1287,1382-1392` prints only `RELEASE STATUS UNAVAILABLE` (`--status`) or `GOVERNED GRADING UNAVAILABLE` (exit `2`) before constructing `Chapter13Orchestrator`.
  - `scripts/verify_dataset_publication.py:596-600,703-715,914-938,1005-1039` prints `public_banner`, strips non-public diagnostic details in `_Report.check` (keeping only `REQUIRED_FIELDS` names at `:349`, fixed `schema_version` text at `:387-392`, `staged-<stamp>` on `R0` only when `version_ok` holds at `:915-916`, and three fixed `UNAVAILABLE` codes on `P6`), enforces `_is_valid_filename` before `V0` (`:811-813`), uses nonblocking `O_NOFOLLOW`/`S_ISREG` `_read_snapshot` on `version_path` and `predecessor_path` (`:619-630,656,829`), checks `staged_version` against `_VERSION_ID_RE` before rendering, and catches `_BoundaryError(type(exc))` without messages (`:100-104`).
- **Python API defect (what goes wrong)**:
  - `generate_diagnostics(..., pre_release=True)` (`chapter_13_diagnostics.py:1135-1139`) -> `_pre_release_preview` (`:1084-1104`) -> `load_sealed_grading(..., quiet=True)` (`:213-460`) does not catch exceptions. Any direct Python caller receives raw exceptions and tracebacks carrying the staged version path, `version_id`, and `sha256`. Also, `:368-377` parses `rows[idx]["draw"]` for `actual_draw` even though `_pre_release_preview` discards it, and `:428` is unguarded if `load_sealed_grading(..., quiet=True, write_grades=True)` is ever called directly.
  - **Concrete trigger**: Call `generate_diagnostics(pool_source="sealed", dataset_pointer=p, write_grades=False, pre_release=True)` where `p` points to a valid manifest (`record_count: 0`, matching `sha256` and `size_bytes`) for an empty `[]` version file `daily3-20990101T020000000000Z-0123456789ab.json`; `chapter_13_diagnostics.py:259` raises `ValueError: No draws found in .../daily3-20990101T020000000000Z-0123456789ab.json`. Similarly, a changed version file triggers `DatasetIdentityError` containing `frozen.path` at `utils/dataset_publication.py:147`, and a bad manifest triggers `DatasetAuthorityError` at `miner/dataset_authority.py:567-649`.
  - **Confidence**: High.
  - **Smallest change**: Catch exceptions inside `_pre_release_preview` (`chapter_13_diagnostics.py:1084-1104`) and re-raise fixed-code exceptions (`raise ... from None`) without paths, digests, or version names (mapping them cleanly at `:1515-1528`), skip `actual_draw` construction at `:368-377` when `quiet` is `True`, and guard `:428` with `if not quiet:`.

#### Q3 — OBJECTION (`LIVE — on a multi-draw catch-up publication, a multi-arm ledger without --sealed-arm, or an ABSTAINED draw after ledger deletion, chapter_13_diagnostics.py:1092-1104 prints the healthy JSON (exit 0) while grade_sealed_ledger emitted ERROR_* or counted nothing.`)
- **Is the attacker's account right?**: Yes.
  - `_pre_release_preview` (`chapter_13_diagnostics.py:1092-1104`) inspects only `(sealed.get("due_grade") or {}).get("state")` and the seven flags in `_PRE_RELEASE_WARNINGS` (`:1073-1081`), ignoring `new_grades_by_state` (`:396`) and `out["current"]` errors on older draws or non-primary arms (`pool_contract.py:1945-2010` grades all ledger lines regardless of `due_targets` or `arms`).
  - When `sealed_arm` is `None` and `len(seen) != 1` (`chapter_13_diagnostics.py:271-277`), `primary` is `None`, `counted_due` is `False` (`:331-332`), `gov` and `due_unsettled` are bypassed (`:294,305`), and `for_due[0]` (`:278-285`) picks the arm with the lowest `ledger_line` (`(g.get("ledger_line") is None, g.get("ledger_line") or 0)`). Thus ledger order decides whether the healthy JSON is printed even though nothing is counted (G1).
  - Worse, when `primary is None` and an existing `ABSTAINED` grade (`ledger_line=1`) sits in `pool_grades.jsonl` after the ledger is deleted, `for_due[0]` (`:284-285`) sorts `ledger_line=1` (`is None` False) ahead of the new target-level `ERROR_SEAL_DAMAGED` (`ledger_line=None`, `is None` True); `ABSTAINED` skips `counted_ledger_unreadable` (`:342`, gated by `IN_HIT_RATE`) and skips `standing` (`pool_contract.py:1864,2290`), so `_pre_release_preview` emits the healthy JSON even when **seal damage happened on the newest draw itself**.
- **Does the advisor's sentence describe what the code does, completely?**: No. `"the label speaks for the newest draw and one arm"` omits that: (1) when `primary is None`, no arm is primary (`counted_due=False`), ledger line order arbitrarily chooses which arm `due_grade` represents, and an `ABSTAINED` record masks newest-draw `ERROR_SEAL_DAMAGED`; and (2) four of the seven `_PRE_RELEASE_WARNINGS` (`seal_damaged_after_final`, `seal_loss_seen`, `torn_grade_line`, `release_record_error` at `chapter_13_diagnostics.py:1074-1080`) are file/version-wide across draws and arms rather than scoped to the newest draw and one arm.
- **Concrete trigger**: Create a two-draw sealed ledger (oldest draw has a bad pool value yielding `ERROR_VALUE`, newest draw has a valid `GRADED_HIT`), or a two-arm ledger with no `--sealed-arm` where `arm_a` on line 1 `ABSTAINED` and `sealed_pools.jsonl` is then deleted after initial grading; running `chapter_13_diagnostics.py --dry-run --pool-source sealed --pre-release` prints `{"status": "RELEASE STATUS UNAVAILABLE", "version": "staged-...", "checked": "DATASET AND SEALED GRADING ONLY"}` with exit `0`, while the ordinary dry run reports `ERROR_VALUE` or `ERROR_SEAL_DAMAGED` in `new_grades_by_state` (`counted_due=False`).
- **Confidence**: High.
- **Smallest change**: In `_pre_release_preview` (`chapter_13_diagnostics.py:1092-1104`, with `load_sealed_grading` passing a boolean summary if needed), refuse the healthy label whenever `primary is None` on multi-arm ledgers, whenever `new_grades_by_state` or `out["current"]` contains any non-superseded `ERROR_*` state (or `seal_file_damage` is non-empty on `due`), so `ABSTAINED` + lost ledger and multi-draw/multi-arm errors cannot return the healthy JSON.

#### Q4 — SUGGESTION (`—`)
- **D17 (`chapter_13_diagnostics.py:415-417`)**: Zero tracked tests fail if `if quiet:` is removed and the ordinary `sealed` output gains `counted_ledger_unreadable` and `outcome_known_unreadable`. `tests/test_grading_link.py:1479-1512` (`test_G17_c13_legacy_unchanged`) runs only `pool_source="legacy"`; `tests/test_u5_grading_output.py:107-108` checks only `due_record_*` and `grades_written` in `normal["sealed_grading"]`; and `tests/test_grading_link.py:2255-3143`, `tests/test_c13_audit_result_g.py:846-857`, and `tests/test_b161_sealed_write_back.py:464` inspect individual fields rather than the full key set of `sealed_grading`.
- **D23 (`scripts/verify_dataset_publication.py:732,863`)**: Zero tracked tests fail if `object_pairs_hook=_unique_object` also runs under `--release-safe` alone, because `tests/test_u5_verifier_release_output.py` and `tests/test_u5_verifier_chain.py:88-105` only pass unique-key JSON to `release_safe=True`, and `test_predecessor_rejects_duplicate_manifest_key` (`tests/test_u5_verifier_chain.py:108-113`) passes `predecessor_path=prior`.
- **D27 (`scripts/verify_dataset_publication.py:640-644`)**: Zero tracked tests fail if `_unique_object` rejects duplicate keys only when their values differ, because `make_publication` (`tests/test_u5_verifier_chain.py:25-26,44-45`) uses `999` vs `723` and `test_predecessor_rejects_duplicate_manifest_key` (`:112`) prepends `"private-marker"` against a distinct existing value.
- **Disposition**: Limit (the production code at `chapter_13_diagnostics.py:415` and `scripts/verify_dataset_publication.py:642,732,863` already behaves correctly, and the off-mode comparison covered D17), with a **suggestion** to add three small regression assertions in `tests/test_u5_grading_output.py` and `tests/test_u5_verifier_chain.py`.

#### Q5 — NO OBJECTION (`—`)
One answer per item (distinguishing wording vs behaviour that could mislead an operator):

1. **G2 (`check_released` in `utils/dataset_release.py:539`, stale `READY_lg07.md` text)**: **Limit.** Uncalled `check_released` is an intentional scope boundary (`RELEASE STATUS UNAVAILABLE` is fail-closed behaviour; `READY_lg07.md` saying "no matches" is stale doc wording). A reader sees `UNAVAILABLE`, not `RELEASED`, so they will not misread an unreleased version as released.
2. **G4 (genesis draw -> `ERROR_MISSING`; backfill -> `DUE GRADE UNSETTLED`)**: **Limit.** **Behaviour** inherited from main (`pool_contract.py:2007`, `chapter_13_diagnostics.py:305-308`, `:1163`). A reader unfamiliar with genesis/backfill might investigate a non-faulty stream, but it matches the ordinary dry run and never grants a false healthy label.
3. **N8 (repeated manifest key prints `[M1] FAIL pointer manifest is valid JSON`)**: **Limit.** **Wording** (`scripts/verify_dataset_publication.py:730-738`): refusal (`FAIL`, exit `1`) is right; only the check description names syntax rather than duplicate keys.
4. **N9 (unfinished last ledger line `ledger_open_tail` still prints label)**: **Limit.** **Behaviour** (`pool_contract.py:870-873,1946`, `chapter_13_diagnostics.py:409,1073-1081`): when `due` itself lacks a closed record, `grade_ledger` emits `ERROR_MISSING`; only when `due` is already closed and graded does a trailing incomplete line still yield the healthy label (same as ordinary mode, which logs `ledger_open_tail` in JSON with no warning).
5. **N10 (`DUE GRADE MISSING` vs `ERROR_MISSING`)**: **Limit.** **Wording** (`chapter_13_diagnostics.py:1069,1096,1098`): both signal failure/absence and withhold the healthy label.
6. **Wrong manifest `last_draw`**: **Limit.** **Behaviour** (`miner/dataset_authority.py:92-99`, `chapter_13_diagnostics.py:248-259`): `--pre-release` alone gives the healthy label (same as ordinary run), though `verify_dataset_publication.py` fails `V7` (`scripts/verify_dataset_publication.py:899-909`).
7. **Folder in place of `pool_grades` (`grades/folder`)**: **Limit.** **Behaviour** (`pool_contract.py:1596-1597`): `_read_grades_ex` treats non-regular `pool_grades` as empty, grading the ledger fresh in dry-run/preview (same as ordinary dry run; only arises from a misconfigured directory path).
8. **Folder or missing file in place of `outcome_known_log` (`known/folder`)**: **Limit.** **Behaviour** (`pool_contract.py:490-491,617,2017-2018`): read as empty log, failing safe (`ERROR_SEAL_UNPROVEN`) on fresh draws and silent on already-final draws (same as ordinary dry run).
9. **Symlinked current version file passes ordinary checker, fails opted-in checker**: **Limit.** **Behaviour** (`scripts/verify_dataset_publication.py:619-630,829`): opted-in mode uses `O_NOFOLLOW` on `version_path`, failing closed (`FAIL`, exit `1`) against symlink TOCTOU swaps.
10. **N1 (strict-ASCII `--release-safe` traceback)**: **Limit.** **Behaviour** (`scripts/verify_dataset_publication.py:454,991`): `"—"` in `sentinel_header` causes `UnicodeEncodeError` (exit `1`) only under explicit `ascii:strict` encoding, not VM101's UTF-8 locale, and leaks no dataset value.
11. **N2 (misspelled options echo through ordinary parser)**: **Limit.** **Behaviour** (`chapter_13_diagnostics.py:1405`, `chapter_13_orchestrator.py:1286`, `scripts/verify_dataset_publication.py:1012`): echoes only the caller's own argv token.
12. **N3 (orchestrator parser prints `INVALID DIAGNOSTICS ARGUMENTS`)**: **Limit.** **Wording** (`chapter_13_orchestrator.py:51,1287`, `chapter_13_diagnostics.py:1399-1401`): exit `2` is right.
13. **N4 (`--release-safe` cannot exit `0`; exit `2` shared with bad args and missing pointer)**: **Limit.** **Behaviour** (`scripts/verify_dataset_publication.py:725,914-937,1002,1007`): intentional that `--release-safe` never exits `0`; exit `2` on usage errors follows standard `argparse` and is distinguished from `UNAVAILABLE` by stderr vs `TERMINAL STATE: UNAVAILABLE`.
14. **N7 (ordinary `--help` omits new options)**: **Limit.** **Behaviour** (`chapter_13_diagnostics.py:1493`, `chapter_13_orchestrator.py:1382`, `scripts/verify_dataset_publication.py:1024`): intentional to preserve off-mode `--help` and abbreviation parity.

#### Q6 — SUGGESTION (`—`)
- **Does any assertion pass whatever the code does?**: No assertion across the 35 test functions in `tests/test_u5_grading_output.py`, `tests/test_u5_verifier_chain.py`, and `tests/test_u5_verifier_release_output.py` is vacuous; every test checks concrete return codes, stdout/stderr strings, returned dicts/tuples, or absence of writes/calls. Two small assertion omissions exist: `tests/test_u5_verifier_chain.py:79-85` (`test_direct_edge`) checks `report.rows[-1][0] == "P6"` and `verdict == "UNAVAILABLE"` on `"root"` without asserting `"ROOT EVIDENCE UNAVAILABLE"` in `report.rows[-1][3]`, and `tests/test_u5_verifier_release_output.py:19-25` does not assert `stdout == ""`.
- **Does `test_preview_classifies_every_grade_state` (`tests/test_u5_grading_output.py:293-316`) read the grader's own list of states or a copy?**: It imports `pool_contract as pc`, reads `pc.STATES` directly (`pool_contract.py:129-131`, covering the 13 states at `:116-128`), asserts `set(pc.STATES) == healthy | other` (using an expected classification partition in the test), and loops over `(*pc.STATES, None, "private-marker", ["private-marker"])` with mocked `load_sealed_grading`.
- **Which missing case matters most?**: Multi-draw and multi-arm sealed streams (including multi-arm without `--sealed-arm` and `ABSTAINED` + deleted ledger) in `tests/test_u5_grading_output.py` — every real-fixture test uses `tests/test_c13_audit_result_g.py:393-432` (1 draw, 1 declared arm), which left B1 and G1 unexercised; secondarily, pinning ordinary `sealed_grading` key absence for D17 (`tests/test_u5_grading_output.py:107`) and testing `"ROOT EVIDENCE UNAVAILABLE"` on `"root"` (`tests/test_u5_verifier_chain.py:84`).

#### Q7 — NO OBJECTION (`—`)
- Both paths start with `frozen = resolve_pointer(dataset_pointer)` (`chapter_13_diagnostics.py:248`), which executes `miner/dataset_authority.py:537-687` (`verify_record_count=True`) and `_count_records_stream` (`:223-231`). That validates the file as a regular file matching `size_bytes` and `sha256` and ensures `isinstance(data, list)` under locale text decoding.
- On an **unchanged** version file in this UTF-8 environment (`en_US.UTF-8`), `_read_frozen_records(frozen)` (`utils/dataset_publication.py:141-154`, using `json.loads(bytes)`) and `PC.load_rows(frozen.path)` (`pool_contract.py:894-901`, using `open(path, "r")` + `json.load`) parse the exact same JSON list and yield identical `rows` and `due = PC.latest_draw_key(rows)` (`pool_contract.py:271-276`). `load_rows`'s `{"draws": [...]}` branch (`pool_contract.py:898-899`) is unreachable after `resolve_pointer`.
- The two can only diverge under: (1) **concurrent replacement of `frozen.path` between `:248` and `:253`/`:255`**, where `_read_frozen_records` re-checks `S_ISREG` and `sha256 == frozen.sha256` (`utils/dataset_publication.py:134-147`) and refuses with `DatasetIdentityError` while `PC.load_rows` silently reads the new file (including `{"draws": [...]}`); or (2) a non-UTF-8 locale (e.g., `latin-1`) on a list containing non-ASCII UTF-8 bytes in a field not validated by `resolve_pointer`, where `open(..., "r")` uses the locale codec and `json.loads(bytes)` uses UTF-8.

---

### 3. Non-vacuity

Every test, gate, and comparison in the package under review (counts match the 31, 30, and 6 pytest items reported):

- **`tests/test_u5_grading_output.py` (18 functions, 31 pytest items)**:
  - `test_governed_dry_run_projection` (`:10-29`): 3 states (`GRADED_HIT`, `GRADED_MISS`, `ABSTAINED`); compares `write_grades is False`, `quiet is True`, returned 3-key dict, empty capsys.
  - `test_governed_write_refused_before_loading` (`:32-38`): 1 item; verifies `load_sealed_grading` not called and `ValueError("GOVERNED GRADING UNAVAILABLE")`.
  - `test_governed_status_excludes_historical_files` (`:41-50`): 1 subprocess item; compares exit `0`, `"RELEASE STATUS UNAVAILABLE\n"`, empty stderr.
  - `test_b161_identity_in_normal_output_and_no_pre_release_writes` (`:53-122`): 2 items (`True`/`False`); compares normal `due_record_*` keys, `grades_written`, `grade_state`, `grades.jsonl` contents, stdout warning, `pre_release` dict, `write_modes == [True, False]`, empty `tmp_path`, empty capsys.
  - `test_preview_reports_damage` (`:130-162`): 5 fault items (`pointer`, `version`, `grades`, `ledger`, `release`); compares ordinary vs preview exit codes, exact preview stdout/stderr, `tree_sha` equality, and ordinary stdout warning (on `ledger` and `release`).
  - `test_grader_warnings_only_in_ordinary_output` (`:165-190`): 2 items (`unsettled`, `torn`); compares warning presence in ordinary output vs exact preview stdout (`DUE GRADE MISSING\nDUE GRADE UNSETTLED\n` or `GRADE FILE TORN LAST LINE\n`) and empty stderr.
  - `test_diagnostics_short_forms` (`:193-211`): 1 item (3 CLI invocations); compares `--p` ambiguity message, `--pre` unrecognized arg error, absence of `--pre-release`, and `prediction_pool_path` routing.
  - `test_preview_parser_withholds_arguments` (`:214-219`): 1 item; compares `SystemExit(2)` and `("", "INVALID DIAGNOSTICS ARGUMENTS\n")`.
  - `test_preview_cli_refuses_non_dry_run` (`:222-226`): 1 item; verifies `generate_diagnostics` not called, exit `2`, `("GOVERNED GRADING UNAVAILABLE\n", "")`.
  - `test_orchestrator_refuses_before_starting` (`:229-238`): 4 mode items (`--once`, `--approve`, `--clear-halt`, `--daemon`); verifies `Chapter13Orchestrator` not called, exit `2`, `("GOVERNED GRADING UNAVAILABLE\n", "")`, untouched halt file.
  - `test_preview_reports_damage_after_final` (`:241-271`): 1 item (2 loop cases `release_bad` False/True); compares ordinary warnings, preview exit `0`, exact 2-line / 4-line status text, empty stderr, `tree_sha`.
  - `test_preview_exception_boundary` (`:274-290`): 2 items (`RuntimeError`, `FileNotFoundError`); compares ordinary stdout leak (`"private-marker"`) vs preview exit code and `(status + "\n", "")`.
  - `test_preview_classifies_every_grade_state` (`:293-316`): 1 item (16 state checks); compares `set(pc.STATES) == healthy | other` (13 states) and exact output dict for all 13 `pc.STATES` + `None` + `"private-marker"` + `["private-marker"]`.
  - `test_preview_checks_the_resolved_version_bytes` (`:319-335`): 1 item; mutates version bytes after `resolve_pointer`, compares exit `99`, `("DATASET VERSION INVALID\n", "")`.
  - `test_preview_dry_run_refuses_legacy` (`:338-342`): 1 item; verifies `generate_diagnostics` not called, exit `2`, `("GOVERNED GRADING UNAVAILABLE\n", "")`.
  - `test_preview_parser_rejects_attached_value` (`:345-354`): 2 items (`diagnostics`, `orchestrator`); compares `SystemExit(2)` and `("", "INVALID DIAGNOSTICS ARGUMENTS\n")`.
  - `test_orchestrator_preview_status_does_not_open_history` (`:357-363`): 1 item; verifies `Chapter13Orchestrator` not called, exit `0`, `("RELEASE STATUS UNAVAILABLE\n", "")`.
  - `test_preview_reports_unreadable_outcome_log` (`:366-385`): 1 item; compares ordinary `"ERROR_SEAL_UNPROVEN"` vs preview exit `0` and `("ERROR_SEAL_UNPROVEN\nOUTCOME KNOWN LOG UNREADABLE\n", "")`.
- **`tests/test_u5_verifier_chain.py` (11 functions, 30 pytest items)**:
  - `test_direct_edge` (`:68-85`): 16 variants (`append`, `altered`, `equal`, `self`, `missing`, `corrupt`, `root`, `link`, `duplicate`, `later`, `bool`, `order`, `wrong-name`, `digest-collision`, `current-duplicate`, `equal-stamp`); compares `verdict == state`, `report.rows[-1][0] == "P6"`, `current.name not in repr(report.rows)`. (Omits checking `_ROOT_UNAVAILABLE` text on `"root"`.)
  - `test_public_mode_labels_only_consistent_version` (`:88-96`): 1 item (2 checks: valid version -> `UNAVAILABLE` + staged label in rows + `current.stem` absent; corrupted version -> `FAIL` + staged label absent).
  - `test_public_mode_fails_on_alias_mismatch` (`:99-105`): 1 item; compares `verdict == "FAIL"` and `"A1"` in `report.failed`.
  - `test_predecessor_rejects_duplicate_manifest_key` (`:108-113`): 3 key items; compares `verdict == "FAIL"` (differing duplicate values only).
  - `test_predecessor_requires_manifest_endpoints` (`:116-122`): 2 key items; compares `verdict == "FAIL"` on extra endpoint keys.
  - `test_predecessor_accepts_compatibility_links` (`:125-132`): 2 items (`manifest`, `alias`); compares `verdict == "PASS"`.
  - `test_unavailable_predecessor_line` (`:135-141`): 1 item; compares exit `2`, `"P6] UNAVAILABLE" in out`, `"P6] FAIL" not in out`.
  - `test_predecessor_distinguishes_practice_lineage` (`:144-151`): 1 item; compares `verdict == "UNAVAILABLE"` and `"PRACTICE CHAIN UNAVAILABLE"` in last row detail.
  - `test_predecessor_fifo_returns_promptly` (`:154-164`): 1 item (5s timeout subprocess); compares exit `2`, `"PREDECESSOR EVIDENCE UNAVAILABLE" in stdout`, empty stderr.
  - `test_predecessor_snapshot_refuses_nonregular_file` (`:167-172`): 1 item; monkeypatches `verifier.os.fstat` to `S_IFIFO` and checks `_BoundaryError`.
  - `test_predecessor_attached_value_uses_private_parser` (`:175-181`): 1 item; compares `SystemExit(2)` and `("", "INVALID VERIFIER ARGUMENTS\n")`.
- **`tests/test_u5_verifier_release_output.py` (6 functions, 6 pytest items)**:
  - `test_missing_manifest_public_rows` (`:11-16`): 1 item; compares `state == "UNAVAILABLE"`, `"private-marker" not in repr(report.rows)`, empty stdout.
  - `test_governed_parser_does_not_echo_bad_arguments` (`:19-25`): 1 item; compares subprocess exit `2` and `stderr == "INVALID VERIFIER ARGUMENTS\n"`.
  - `test_staged_label_matches_shared_helper` (`:28-32`): 1 item; compares `verifier._staged_label` == `staged_label` on 1 valid name string.
  - `test_short_forms_keep_the_old_parser` (`:35-46`): 1 item (2 flags `--p`, `--r`); compares `SystemExit(2)`, empty stdout, argparse error text, absence of `--release-safe` and `--predecessor`.
  - `test_public_banner_withholds_paths` (`:49-59`): 1 item; compares `state == "UNAVAILABLE"`, `public_banner` prefix, `"private-marker" not in out + err`.
  - `test_public_refuses_invalid_filename_before_opening` (`:62-82`): 1 item; hooks `_read_snapshot` to assert `outside_grammar` is never read and compares `state == "FAIL"`.
- **Source gates/comparisons that compare nothing (by design)**:
  - `scripts/verify_dataset_publication.py:914-918` (`R0`) always passes `ok=False` without comparing release evidence (`check_released` has no caller); it compares `version_ok` (18 checks `M0`–`V7`) only to decide whether to emit `staged-<stamp>`.
  - `chapter_13_orchestrator.py:1386-1392` compares only `args.status` (`1` flag) and unconditionally refuses all other `--pre-release` modes.
  - No test assertion in the 35 test functions compares nothing.

---

### 4. Findings (most serious first; known recorded items omitted as statuses)

1. **Missed governing documents in `## Prior record` (`AGENTS.md` §"Prior record").** S1 omitted `docs/DATASET_PUBLICATION_SCHEMA_v1.md` (the frozen Phase 6-P0 schema cited at `scripts/verify_dataset_publication.py:17`, which defines `predecessor_sha256`, `dataset_lineage_id`, `L001`/`L002` correction lineage breaking chains, `first_draw`/`last_draw`, and `version_id`/`filename` invariants verified by `--predecessor`/`P6`). `## Prior record` also omitted `docs/TODO_CONSOLIDATED.md:546` (row C25, REV9) and left unread `docs/exchange/to_beta/X-U5A-VERIFIER-OUTPUT_R1_ALPHA_REVIEW_REQUEST_fixed_output.md` and `docs/exchange/to_beta/X-U0-LABEL_R1_ALPHA_REVIEW_REQUEST_staged_label.md`, which record REV9 §5.3 item 5, §5.4.5, §5.8.1 (including rule 6 on practice streams), §9.1 unit U5, §9.4, and owner rulings RF:575 and RF:4306. (By inspection, the code under review agrees with `docs/DATASET_PUBLICATION_SCHEMA_v1.md` §2–§4, including returning `ROOT EVIDENCE UNAVAILABLE` when `predecessor_sha256` is `null`.)
2. **LIVE multi-arm / `ABSTAINED` / multi-draw false-healthy preview beyond the advisor's wording (`chapter_13_diagnostics.py:271-297`, `:331-342`, `:1092-1104`).** When `sealed_arm` is omitted and multiple arms exist (`primary is None`), `counted_due` is `False`, `gov` and `due_unsettled` are bypassed, and `for_due[0]` (`:284-285`) selects an arm arbitrarily by ledger order; if that arm's line is `ABSTAINED` (`ledger_line=1`) and the ledger is deleted, `for_due[0]` hides target-level `ERROR_SEAL_DAMAGED` (`ledger_line=None`) on the newest draw itself and outputs the healthy label. Separately, four of `_PRE_RELEASE_WARNINGS` (`:1074-1080`) are file/version-wide rather than newest-draw/one-arm scoped.
3. **THEORETICAL Python-API exception leak in `generate_diagnostics(..., pre_release=True)` (`chapter_13_diagnostics.py:248-259`, `:1084-1104`, `:1135-1139`).** While the CLI wrapper at `:1515-1528` catches exceptions, direct Python callers of `generate_diagnostics(..., pre_release=True)` receive raw `ValueError(f"No draws found in {frozen.path}")` (`:259`), `DatasetAuthorityError`/`DatasetIdentityError` from `miner/dataset_authority.py:567-649` and `utils/dataset_publication.py:145-153`, and `ValueError` from `pool_contract.py:1631,900`, exposing `frozen.path`, `version_id`, `sha256`, and file paths.
4. **Unguarded `print` on `owner_notice_failures` under `quiet=True` (`chapter_13_diagnostics.py:428`).** Unlike `:364,421,438,450`, `:428` is not guarded by `if not quiet:`. Unreachable through `_pre_release_preview` because `write_grades=False` prevents `owner_notice_failures` (`pool_contract.py:2012,2031`), but a direct `load_sealed_grading(..., quiet=True, write_grades=True)` call would print OS error paths to stdout.
5. **Unneeded `actual_draw` indexing in `quiet=True` mode (`chapter_13_diagnostics.py:368-377`).** `_pre_release_preview` (`:1088`) discards `actual_draw`, yet `load_sealed_grading` still indexes `rows[idx]["draw"]` (`:369`) even though `_read_frozen_records` (`utils/dataset_publication.py:152`) checks only `type(records) is list`, exposing Python callers to `KeyError`/`TypeError` on malformed row objects.
6. **Missing regression assertions in the new test suites (`tests/test_u5_verifier_chain.py:79-85`, `tests/test_u5_grading_output.py:107`, `tests/test_u5_verifier_release_output.py:19-32`).** `test_direct_edge` does not assert `"ROOT EVIDENCE UNAVAILABLE"` (`_ROOT_UNAVAILABLE`) on `"root"`; `tests/test_u5_grading_output.py` tests only mocked state transitions or single-draw/single-declared-arm streams (missing B1/G1 and D17); `test_governed_parser_does_not_echo_bad_arguments` does not assert `stdout == ""`, and `test_staged_label_matches_shared_helper` tests one valid string only.

*(Known recorded items — `B1`, `G1`, `G2`, `G3` [`D17`, `D23`, `D27`], `G4`, `N1`–`N4`, `N7`–`N10`, wrong `last_draw`, `grades/folder`, `known/folder`, symlinked current version file, ordinary modes / `B140`, six unread side files — are tracked statuses, not listed as findings.)*

---

### 5. Not handled

- **Running any tests, suites, or programs**: forbidden by review rules (all counts and runtime behavior are cited from static code inspection and the request's reported numbers).
- **Attack probe scripts, outputs, and `READY_lf07.md`**: not present in this repository copy.
- **Unchanged grading rules in `pool_contract.py` (outside `:1730`, `:1806`, and helpers reached by `load_sealed_grading(..., quiet=True)`) and ordinary Chapter 13 / WATCHER `B140` output**: explicitly out of scope.
- **Future wiring of `utils/dataset_release.py` (`check_released`, M1 items 5/16/17), sieve, pipeline steps, and hit rate**: explicitly out of scope.
- **Live host state, `/home/michael/miner_staging/`, `logs/`, rigs, and real pointer/version/ledger files**: not accessed per review boundary.
