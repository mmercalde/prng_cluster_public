# X-U5A-VERIFIER-OUTPUT R1: Alpha review request. CODE review before commit (scraper unit U5a, the dataset verifier prints fixed output only)

## Prior record

**Thread check.** X-U5A-VERIFIER-OUTPUT is a new thread. It is the first review of U5a's code. The design thread is
X-6P2-SCRAPER R1, R2 and R3 (`docs/exchange/LEDGER.md:73`, `:137`, `:141`). That thread is where the rule comes from:
- R1 Q7 (`from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md:64-66`): apply the output rule to "failure output from the verifier"; V6/V7 print whole endpoint objects.
- R2 Q5 (`from_beta/X-6P2-SCRAPER_R2_BETA_REVIEW.md:67-69`): the default verifier printed a marker twice, through V6 and M6; "a short string can itself be a draw token, so type and length checks on endpoints are insufficient".
- R3 (`from_beta/X-6P2-SCRAPER_R3_BETA_REVIEW.md:119`): "Verify the U4 output rules before network-enabled dry runs". R3 finding 1 (`:7`, `:139`): a post-publication verifier PASS comes before enablement. R3 Q5 (`:85-89`) is about grade output before release, not the verifier. It is deferred (`DEFERRED.md:46`).

**Governing brief: REV9**, `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md`, sha256 `d249f7ed897e326c630fb77f87d9a0b549b611bc498350b82ae8a4bdf775a39a`, 3,287 lines. It is not on main. Row C25 (`docs/TODO_CONSOLIDATED.md:476`) names it as the current brief. The lead puts a read-only copy in the records folder.
- §5.3 items 1 and 2 (REV9:1340-1367) are the rule built here.
- §5.3 item 5 (REV9:1370-1371) and §5.8.1: the name, version id and digests of a staged, unreleased version print as a label. That is not in U5a (see L6).
- §9.1, unit U5 (REV9:2493): "the output rule in the verifier (§5.3) … the label in both (section 5.8.1)". REV9:2500: "Both output rules of U5 land before the first real candidate is staged; they may land ahead of the rest of U5."
- REV9:1282: the verifier has no release check "on purpose: it must be able to check a bad or unreleased pointer … it prints no value once U5 lands (§5.3)". REV9:2087 lists its print sites for the label as U5's.

**Owner rulings** (ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, git-ignored; cited as RF:<line>):
- RF:2641 and RF:2717 (2026-12-19): Gemini's first job is U5a.
- RF:4181 (12-21 4:53 PM block, item 2): "U5a: the Claude attack, then Beta, then the landing proof, as the rule says."
- RF:4210 (12-21 5:23 PM block, item 3): "U5a: one fix round (round 1 of 2) … A2 (the formatter refuses any text that is not a fixed code or a grammar-checked field) and the attacker's 19 tests. A1 is a stated change in READY and the Beta request. Addition: before Beta, run the new verifier read-only against the three real published files on VM101 … They must still PASS, with the same exit code as the old verifier."
- RF:4252 (12-21 6:10 PM block, item 3): "U5a's two A1 rows: bring them with your recommendation once you have read them." He ruled on 2026-12-22 9:35 AM (RF:4279, item 3): "keep both".
- RF:4225, RF:4264: relay order. B193 R1 goes first, then B150 R2, then U5a.
- RF:575 (12-11 09:17): "A staged file's name counts as holding an unreleased draw value." That is §5.3 item 5. It is not built here.

**Master-list rows.** B177 (`docs/TODO_CONSOLIDATED.md:427`): the 12-19 Gemini run g001a of U5a wrote nothing. B191 (`:441`): `miner/dataset_authority.py:80` takes non-ASCII digits and a trailing newline; OPEN, not placed. C25 (`:476`): REV9 is the brief; the seven decisions N1 to N7 are not in it yet. Of those, only N7 (Gemini as a builder) touches U5a, and the owner chose U5a as that job (RF:2641).

**Searches run** (2026-12-22, worktree at `92813f9`). Scope:
`S="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_[!R]* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/"`.
Each pattern ran as `grep -rlE "<pattern>" $S` and `grep -nE "<pattern>" RF`. Scopes with 0 hits are left out.

(a) The item's own words:

| Pattern | Repo hits | RF lines | What the hits are (read) |
|---|---|---|---|
| `U5a` | TODO (row B177 only) | 2487-2780 (Gemini job, 12-19), 4002-4127 (Gemini plan), 4181, 4210, 4225, 4241, 4252, 4263, 4264 | Rulings above. No other row. |
| `verify_dataset_publication` | catalog `:808` (a file list); 8 exchange files | none | X-6P2-SCRAPER R1, R2 (Beta) and R1-R3 (Alpha) are anchors and the rule's source. X-E2E-GRADER-LANDED R1 `:45` and X-LANDING-STALL R1 `:21`, R2 `:10` are file lists. They do not decide output. |
| `output rule` | X-6P2-SCRAPER R1 `:66`, R3 `:119` (Beta) | none | Above. |
| `fixed output` | none | none | — |
| `MALFORMED` | TB_RULING_REQUEST_D5_EXCEPTION_PRECEDENCE; TODO row B183; RELAY_PROTOCOL; GEMINI_RELAY_PROTOCOL; X-U2-DRAW-SOURCE R1 request | none | These are other subsystems' codes. None is about this verifier. |
| `EXTRA_FIELD\|DECLARED_DIFFERS` | none | none | — |

(b) What the code touches:

| Mechanism | Pattern | Repo hits | RF lines | Governing? |
|---|---|---|---|---|
| Output wall and redaction | `redact` | 9 exchange files: X-6P2-SCRAPER R1, R2 (Beta), R2 (Alpha); X-ITEM6-PLAN, X-ITEM7-PLAN; LEDGER | 3281 (B119's N04, another gate's fixture) | Only X-6P2-SCRAPER is about the verifier. ITEM6 and ITEM7 are about the loop and grading output. |
| | `output wall` | none | none | — |
| | `X-6P2-SCRAPER` | TODO; 18 exchange files | 267 (R3 relay yes), 3873 (U2 request fix) | Yes, R1-R3 as above. |
| Version-name grammar | `B191` | TODO `:441`; X-U2-DRAW-SOURCE R1 request (lists it as another unit's row) | 3735, 4267 | B191 records the `dataset_authority` twin of A1 rows 7, 8 and 10. It orders nothing for the verifier. |
| | `DATASET_PUBLICATION_SCHEMA` | catalog `:345` ("FROZEN", schema 1); PROPOSAL_STEP1_SEARCH_RECORD `:53`; 24 exchange files | none | The schema doc §2 and §3 decide A1. Of the 24 exchange files, a grep for grammar words found only X-F2-POINTER-READ R3 `:41`, Beta's THEORETICAL objection on a non-ASCII stamp digit in the F2 reader. It concerns A1 row 8. The 24 were not read in full. |
| | `VERSION_FILENAME_RE` | TODO (row B191) | none | As B191. |
| Exit codes, sentinel | `X-LANDING-STALL` | 11 exchange files | none | R1 `:21` and R2 `:10` list the verifier as a `daily3_current.json` reader. R2 Beta `:29` asks that a counted-grade verifier be reviewed before main, which is a review-class precedent. Nothing decides this verifier's exit codes. |
| | `TERMINAL STATE`, `DATASET_PUBLICATION_VERIFIER` | none | none | `git grep 'TERMINAL STATE' -- '*.py' '*.sh'` finds only the verifier (`:427`, `:452`). No code reads its sentinel. |
| Unreleased values in logs | `C25` | TODO `:476`; one CHAPTER/AUDIT; 7 exchange files | 2439, 2474, 3874-3876, 3919, 3928, 3949, 4198, 4269 | C25 names REV9. 3919/3928 change REV9 §3, §4 and §7 only, not §5.3. |
| | `unreleased` | TODO rows B139, B140; 3 exchange files | 532-642 (12-11 backup rules), 2494, 2521 (raw pages) | RF:575 is §5.3 item 5 (not built, L6). The rest are about backup copies, not verifier output. |
| | `staged[- ]label` | none | none | The rule is worded "the label" in REV9 §5.8.1. |

**Labels**

| Item | Label |
|---|---|
| U5a code (Gemini g908a build, Claude fix round s522a) | NEW (code). The work is ALREADY RECORDED as ordered (REV9 §9.1, RF:2641, RF:4181, RF:4210). |
| The formatter as the wall (A2) and the attack's 19 tests | ALREADY RECORDED (RF:4210) |
| A1, the 14 PASS/FAIL changes | ALREADY RECORDED as a stated change (RF:4210). Rows 3 and 8: kept by the owner (RF:4279). |
| A4, A5, L1, L2 | ALREADY RECORDED (ATTACK_s520a). L3 is row B191. |
| The `path` grammar; `_Count` checks type, not source; the misuse ending | NEW (design choices inside item 1; Q4-Q6) |
| §5.3 item 5 (the label) not built | ALREADY RECORDED (REV9:2493, 2500; READY_U5a "What remains of U5") |

No item is CHANGES A RULING. One note: the Gemini brief said "the PASS/FAIL logic … stay[s] as [it is]". The owner made A1 a stated change (RF:4210), so A1 changes the brief, not a ruling.

**Not searched:** the host beyond these paths, other machines, the ser8 archives, the private repository, project files outside the repository. REV9 was read from the lead's copy (sha256 above). Nobody ran the publisher (`utils/dataset_publication.py`) to see what values it writes.

## Request

- **Review class: BEFORE COMMIT.** `AGENTS.md` §2, "What you review, and when", first column: "The verifier and launch path for runs that count". This is the dataset publication verifier. It checks the dataset every run reads, and REV9:1282 and R3 finding 1 make its PASS a step before enablement.
- **Base commit:** `92813f9b289a66af9bc6af0e1b5e89a3ac9b8858`. Main is now `381be53`: two exchange landings later, only files under `docs/exchange/` changed. The review clone stays at `92813f9`.
- **Where the work is:** `/home/michael/tfm_worktrees/u5a-beta-r1-20261222`. The lead makes this clone of `92813f9` and applies `package_s530a.diff` there, uncommitted.
  - Records: `docs/drafts/u5a_beta_r1_20261222/`, read-only. It holds this request, `package_s530a.diff`, `READY_s530a.md`, `SHA256SUMS`. The lead adds READY_s522a, ATTACK_s520a, READY_U5a, `mutants_s522a.py` and a REV9 copy (`d249f7ed…`).
  - **Boundary:** write nothing in that clone or in the main checkout except your review file. Run anything under `/tmp`. Every fixture is synthetic. Do not open the real pointer, alias or version file. The lead's run on them is reported below.
- **Files under review** (one changed, two new):

| File | sha256 (from the s530a worktree, package applied on `92813f9`) |
|---|---|
| `scripts/verify_dataset_publication.py` (869 lines; 283 at base) | `4ad750fc1a0390998f12d613e58630d2d184b036e56f7c421a01030b7bf91e3a` |
| `tests/test_u5a_verifier_fixed_output.py` | `3deaf02f06fc00ad8a80cea584b52939e0d4b60c07db54768669fc8a52dc3a0e` |
| `tests/test_u5a_attack_s520a.py` | `a04559c542d9f458c15416c9ab99f0395cb91ad103caf45b794fb869c4935008` |

## What was built

Gemini built the rule (run g908a, on `34caccf`). A Claude agent attacked it (s520a: A1-A5, L1-L4). A Claude agent did fix round 1 of 2 (s522a, on `13a9023`). U2 has landed since. It touched no file here, and the package applies clean on `92813f9`. Standard library only. Nothing is imported from `miner/`.

The wall is one formatter, `_format_diagnostic` (`scripts/verify_dataset_publication.py:498-510`). It takes a layout name from `_LAYOUTS` (`:416-445`) and parts that must be one of five tokens (`:122-167`); `_render_part` (`:460-495`) checks each one:
- `_Code`: printed only if it is in `_CODES` (`:195-200`). That list holds the 20 check ids, their 20 fixed texts, PASS/FAIL/UNAVAILABLE, and the 7 JSON top-level type names.
- `_Field`: printed only if the value passes the grammar of that field in `_FIELDS` (`:383-413`), else `MALFORMED:<name>`. The name comes from the table's third column.
- `_ExcType`: only the type name prints.
- `_Count`: a plain `int >= 0`.
- `_Sub`: a nested layout, put through the same checks.

Anything else raises `_FormatterMisuse` (`:113-119`). Its message is fixed and it is raised `from None` (`:456-457`). `main` turns it into four constant lines and exit 1 (`:448-453`, `:858-865`). Boundary I/O and parse errors become `_BoundaryError(type(exc))` with no message (`:93-98`, `:513-560`). The `path` grammar accepts only this `verify()` call's command-line paths and the folder derived from the manifest path (`:205-219`, registered at `:602`).

**REV9 §5.3 items 1 and 2, one row per rule sentence**

| Rule sentence | Where met (NEW) | Test that shows it |
|---|---|---|
| 1a "All diagnostic text is built by one formatter that accepts only keys, counts, reason codes, hosts, paths and status numbers." | Every print goes through `_format_diagnostic` (print sites `:583`, `:605`, `:833-842`; `:864` prints the constants). The tokens are listed above. Keys are the field names in `_FIELDS`. There are no hosts: the verifier fetches nothing. | pkg `TestFormatterWall.test_direct_call_refuses_free_text_marker_and_three_digit` (`tests/test_u5a_verifier_fixed_output.py:608`), `test_codes_are_closed_and_hold_no_bare_number` (`:655`), `test_call_site_handing_content_ends_in_fixed_fail` (`:702`); attack `test_formatter_refuses_reason_or_detail_text` (`tests/test_u5a_attack_s520a.py:350`); mutants W1, W1b, W3, S16, S16c |
| 1b "Parser and transport exceptions are caught at the boundary and re-raised as a code with no message text from the page (`raise … from None`)." | `:513-560` (`raise _BoundaryError(type(exc)) from None`); `_BoundaryError` holds a type only (`:93-98`) | pkg `test_broken_json_never_leaks_and_prints_exception_type_only` (`:377`), `test_file_and_json_errors_print_exception_type_only` (`:464`); attack `test_unreadable_files_report_type_only` (`:274`); M19. Not caught: A5 and argparse (limits). |
| 2a "The rule holds for every check (M, F, V and A), on a PASS as on a FAIL, with and without `--quiet`." | `_Report.check` renders the detail in both modes (`:570-585`) | pkg `test_required_fields_never_leak_marker_or_three_digit` (`:238`), `test_non_dict_version_records_and_quiet_rows_sanitized` (`:517`); attack `TestLeakSweep` (`:196-291`); M90 |
| 2b "…prints the check id, a fixed text, and a field's content only if that content passes the field's own grammar" | `_render_part`, `_Field` branch (`:467-480`); check text comes from `_CHECKS` by id (`:571`) | pkg `test_every_field_grammar_is_checked_by_the_formatter` (`:634`); W2 |
| 2 table: `date`, a real date | `_is_valid_date` (`:225-232`) | pkg `test_grammar_rejects_length_limit_and_invalid_tokens` (`:333`); S3 |
| 2 table: `session` exactly `midday` or `evening` | `:235-236` | attack `test_grammar_edges` (`:315`); M89, S4 |
| 2 table: digests, 64 lower-case hex | `:239-244`, regex `_SHA256_RE` | pkg `:333`; attack `:315`; S1, S2, S15 |
| 2 table: `version_id`, `filename`, schema §2 | `:247-256`, regexes `:83-84` (ASCII `[0-9]`, `fullmatch`) | attack `test_regexes_equal_utils_dataset_publication` (`:296`), `test_every_manifest_field_and_unread_fields` (`:205`); S12, S13 |
| 2 table: `dataset_lineage_id`, `daily3-combined-L<nnn>` or the practice form | `:259-262`, regexes `:87-88` | attack `:315`, `:329` (L1); S5, S6 |
| 2 table: `size_bytes`, `record_count`, `manifest_schema_version`: never the declared content; the counted number and `DECLARED_DIFFERS` | `_declared_number_suffix`, `_render_declared`, `_render_schema` (`:327-370`); counted values come in as `_Count` (V1 `:714-722`, V5 `:751-757`) | pkg `test_numeric_fields_print_counted_and_declared_differs` (`:420`); S10, S11, S14 |
| 2c "Anything else prints as `MALFORMED:<field name>`, the field name coming from the program's own list." | `:480`; names are constants (`:59-73`) or table keys (`:383-413`) | pkg `:634`, `:238` |
| 2d "Only `date` and `session` of an endpoint are read for printing; an extra field is reported as `EXTRA_FIELD`, without its name or content." | `_render_endpoint` (`:336-350`). Version-file records also allow `draw` (`:62`); it is never printed. | pkg `test_extra_endpoint_field_on_passing_fixture` (`:299`); attack `test_endpoint_keys_and_values` (`:220`), `test_record_fields_and_record_shapes` (`:230`); S7, S8 |
| 2e "JSON and file errors print the exception's type only." | `_ExcType` (`:141-147`, `:481-487`) | pkg `:377`, `:464`; attack `:274`, `test_limit_exception_type_name_is_printed_verbatim` (`:377`); M19 |
| 2f "A length limit is not enough: a three-character string can be a draw." | No grammar is a length check | pkg `:238`, `:608` (`737` and `"737"` in every field and every layout); M89 |

**A1: PASS/FAIL changes, BASE against NEW** (s522a's table, synthetic fixtures, child-process runs; "rc" is without / with `--quiet`). Gemini's build gives the same results as NEW on every row.

| # | Input | BASE | NEW | Sentence that orders NEW |
|---|---|---|---|---|
| 1 | `manifest_schema_version` = `1.0` | PASS, 0/0 | FAIL (M4), 1/1 | Schema §3: "`manifest_schema_version` \| int" |
| 2 | `manifest_schema_version` = `true` | PASS, 0/0 | FAIL (M4), 1/1 | Schema §3, as row 1 |
| 3 | `predecessor_sha256` = 64 hex + newline | PASS, 0/0 | FAIL (M6), 1/1 | **None. Stricter than any written rule.** Schema §3 (`docs/DATASET_PUBLICATION_SCHEMA_v1.md:82`) types it `str \| null`, "the digest of the version this one supersedes". "64-hex" is in the `sha256` row and in M6's own text. **Kept by the owner, 2026-12-22 9:35 AM (RF:4279), as stricter than any written rule.** |
| 4 | `size_bytes` a float of the right value | PASS, 0/0 | FAIL (V1), 1/1 | Schema §3: "`size_bytes` \| int" |
| 5 | `record_count` a float of the right value | PASS, 0/0 | FAIL (V5), 1/1 | Schema §3: "`record_count` \| int" |
| 6 | `record_count` = `true`, one record | PASS, 0/0 | FAIL (V5), 1/1 | Schema §3, as row 5 |
| 7 | coherent `version_id`/`filename` + trailing newline | PASS, 0/0 | FAIL (F2), 1/1 | Schema §2: the name grammar and "`version_id` is the filename **without** the `.json` extension" |
| 8 | coherent `version_id`/`filename`, Unicode digits in the stamp | PASS, 0/0 | FAIL (F2), 1/1 | **None. Stricter than any written rule.** Schema §2 (`:46`) says "ISO-8601 basic: YYYYMMDDThhmmssffffff" and never says ASCII. Row B191 calls the same input a fault in `dataset_authority` but orders nothing; Beta X-F2-POINTER-READ R3 `:41` raised it as THEORETICAL. **Kept by the owner, 2026-12-22 9:35 AM (RF:4279), as stricter than any written rule.** |
| 9 | `sha256` = good digest + newline (FAIL both) | FAIL (V2, A1), 1/1 | FAIL (M5, V2, A1), 1/1 | Schema §3: "Full 64-hex digest" |
| 10 | `version_id` = good + newline (FAIL both) | FAIL (F1), 1/1; F2, F3 PASS | FAIL (F1, F2), 1/1; F3 not run | Schema §2, as row 7 |
| 11 | `version_id` not a string | crash: TypeError, 1/1 | FAIL (F1, F2), 1/1 | Schema §3 "str"; REV9 §5.3 item 1 "caught at the boundary" |
| 12 | `filename` not a string | crash: TypeError, 1/1 | FAIL (F1, V0), 1/1 | As row 11 |
| 13 | version file unreadable (chmod 000) | crash: PermissionError, 1/1 | FAIL (V2, V3, A1), 1/1 | REV9 §5.3 item 2 "JSON and file errors print the exception's type only"; item 1 |
| 14 | alias unreadable (copy, chmod 000) | crash: PermissionError, 1/1 | FAIL (A1), 1/1 | As row 13 |

Exit codes change on no row where BASE did not crash. Where BASE crashed, it also exited 1, by traceback. Rows 3 and 8 are stricter than any written rule. Both match the check's own text (`:177`, `:179`) and the direction of row B191.

## Evidence

- **Suites, BASE against NEW** (s530a, 2026-12-22, on `92813f9`; script form, each file in its own process, two at a time; BASE has the two new test files copied in):

| File | BASE | NEW |
|---|---|---|
| `tests/test_u5a_verifier_fixed_output.py` | rc 1, Ran 13, failures 29, errors 4 | rc 0, Ran 13, OK |
| `tests/test_u5a_attack_s520a.py` | rc 1, Ran 19, failures 691, errors 4 (negative control) | rc 0, Ran 19, OK |
| `tests/test_chapter1_p0_corrections.py` | rc 1, 8/12 | rc 1, 8/12, the same four reds |

  The four ch1p0 reds are the same on both sides. They come from the host: "node 'localhost' declares worker_hostname 'zeus-ubuntu-vm' but this machine reports 'kamrui'". Its verifier step (`tests/test_chapter1_p0_corrections.py:204-212`) passed on both sides. `tests/test_s172_phase4_coordinator.py` was not run here (Gate 22 goes red on untracked files); the landing proof runs it. s522a ran it green on BASE and NEW.
- **Mutants:** `mutants_s522a.py`, rerun on `92813f9`: **24 of 24 killed**, file restored byte-identical, both suites green before and after. The before demo still holds: the attack's S16 on Gemini's build printed the marker (rc 1). READY_s522a says "25 of 25"; its table and the runner hold 24.
- **Differential** (s522a, on `13a9023`, not rerun): 1,183 synthetic inputs. Gemini against NEW: 0 differences in state, rows, exit codes, stdout or stderr. BASE against NEW: 94 differing runs, all in the A1 categories.
- **Attack s520a:** no leak on Gemini's build across every required field, `created_utc` and an unknown key × 35 values, endpoints, records, alias targets, broken JSON and bad UTF-8. A2 (the formatter took free text) and A3 (5 surviving mutants) are fixed and pinned. A1 is the table. A4 and A5 are limits.
- **Real files** (the lead, 2026-12-22 9:06 AM, VM101, read-only, main `92813f9` against main + package): pointer, alias and version file. Exit 0 and PASS, full and `--quiet`, old and new; 20 of 20 checks PASS, same ids and order. Size, change time and inode were unchanged. No output was shown or kept. No real file has an A1 shape.

## Questions

**Q1. The wall.** Is there an input (file content, a file layout, or a command-line argument) that makes any print site (`:583`, `:605`, `:833-842`, `:864`) show anything outside the closed list? The closed list is a `_CODES` entry, content that passed its `_FIELDS` grammar, an exception type name, a computed count, or this run's command-line paths. Does the sweep (`tests/test_u5a_attack_s520a.py:196-291`) cover R2 Q5's V6 and M6 cases? One such input is an OBJECTION.

**Q2. A1 is complete.** Is there an input that PASSes (or exits 0) on BASE, FAILs (or exits non-zero) on NEW, and is not in the A1 table? One such input is an OBJECTION. The owner keeps rows 3 and 8; your view on each is welcome.

**Q3. Item 1's words.** Is the closed token set a faithful reading of "accepts only keys, counts, reason codes, hosts, paths and status numbers"? The questioned parts are grammar-checked `_Field` content counted as "keys", and `_ExcType`.

**Q4. `_Count`.** It checks type (`int`, not bool, `>= 0`; `:488-492`), not where the number came from. Today it is used on `len(records)`, the measured size and the row counts only (`:720`, `:756`, `:837`). Is there a call site in NEW where a declared value reaches `_Count`? If not, is a type check enough, or should measured integers have their own type?

**Q5. The `path` grammar.** Command-line paths print only if they are this run's (`:205-219`). The version path prints only as the derived folder plus a grammar-passing name (`:269-277`). An alias target prints only if its folder is empty or the alias's own (`:280-291`). Is this a sound way to keep "paths given on the command line may still be printed" inside item 1? `_CLI_PATHS` is module state, so two `verify()` calls on two threads could print each other's paths. Nothing does that today.

**Q6. The misuse ending.** A programming error ends in exit 1 and four constant lines with no counts (`:448-453`, `:858-865`), after any rows already printed. The Gemini brief said the sentinel block stays as it is. Is FAIL (exit 1) right, or should it be UNAVAILABLE (exit 2) or the normal sentinel block? No code on main reads the sentinel (`git grep 'TERMINAL STATE' -- '*.py' '*.sh'`).

**Q7. Item 5 not in this package.** On a staged, unreleased candidate, NEW prints a grammar-passing `version_id`, `filename` and digests (F1, F2, F3, V0, V2, A0, A1; REV9:2087). REV9:2500 says both output rules land before the first real candidate is staged. Is landing U5a with item 5 named as a limit sound? Is there any path on main today that runs this verifier on a staged candidate?

## Stated limits (not asked to fix; listed so the review can say if one is wrong)

- **L1.** Content that passes a grammar prints, and the grammars allow digits and words (`practice-737-L001`, `daily3-combined-L737`, a stamp that is not a real instant). The rule allows it.
- **L2.** An exception's type name prints as it is. File input cannot choose the type.
- **L3** (row B191). The verifier's regexes are stricter than `miner/dataset_authority.py:80`. They equal `utils/dataset_publication.py`'s (attack `:296`).
- **A4.** The ch1p0 fixture lineage `daily3-ch1p0-fixture-L001` is outside the grammar, so a PASS row prints `MALFORMED:dataset_lineage_id`. The state is unchanged.
- **A5.** A command-line path that is not UTF-8 makes the banner raise `UnicodeEncodeError` (traceback, exit 1, not 2). It is the same on BASE. The text is the path. Pinned by attack `:396`.
- **L6.** §5.3 item 5, the label (Q7).
- From READY_s522a:
  - A call site can still pass a declared integer as a `_Count` (Q4), or a value under the wrong field name; then it prints only if it passes that field's grammar.
  - `_CLI_PATHS` is shared across threads (Q5).
  - argparse's own error text, which holds what was typed, is outside the wall.

## Not asked

The rest of U5: chains and roots (§9.4) and the fixed fields of sealed Chapter 13 (§5.4.5). §5.3 item 3, the redacting assert helper. The B191 fix in `miner/dataset_authority.py`. The publisher. Nothing here touches the sieve, the pipeline steps or the rigs. Nothing here measures hit rate.
