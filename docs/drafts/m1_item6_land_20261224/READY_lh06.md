BUILT: partly
## Prior record

Base: `c7f34e3ba1830764c59b691a24e822f14e24f060`. The first command, `git rev-parse --short=7 HEAD`, printed `c7f34e3` (exit 0). `git apply inputs_launcher/pkg/package_lg06.diff` exited 0. A verbose reapplication to the HEAD copies of the touched paths confirmed both files applied cleanly. No paths or words were hand-refitted.

- **ALREADY RECORDED.** The cx-lg06 implementation and its claims are in `inputs_launcher/pkg/READY_lg06.md`, Disposition and READY. The kill, log, status and coverage findings are in `inputs_launcher/attack/ATTACK_l038a.md`, BREAK, GAP, and §§1–14. The build uses the owner's 2026-12-24 8:37 AM cut-only authorization in the brief. The 8:34 AM direction preserves the earlier-time refusal. The workspace publisher's rule is at `scripts/make_loop_workspace.py:503`.
- **NEW.** The guard removal, two patches, and before/after comparisons in this report. No ruling changed. The build is complete. The proof is partial because three requested probe sources are absent.
- Prior-record searches used `rg -n -i 'stage_release|RealStreamBinding|l038a|REAL_LINEAGE_UNPROVEN'` and `rg -l -i 'M1.*item 6|item 6.*M1|RealStreamBinding'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`, restricted to Markdown. The K3 record is `docs/exchange/to_beta/X-ITEM6_R1_ALPHA_REVIEW_REQUEST_code.md:115`. The broader 6-P2 work is recorded at `docs/TODO_CONSOLIDATED.md:528`. The local package and l038a attack contain the rulings and test evidence specific to this cut.
- `rg --files --hidden -g '!.git/**' -g 'p0_parity.py' -g 'p4_status.py' -g 'g1_good.py'` found no matches (exit 1, zero files). The sources of those probes, the previous l035a attack worktree and report, REV9 outside the clone, the host, SER8 archives and the private repository are NOT CHECKED, outside the clone. The archived p0, p4 and g1 output is present under `inputs_launcher/attack/out/`.
- Scratch and proof logs are under `/tmp/lh06.kBda9P`. The code and patches are in this clone. Team Alpha owns the independent read following this build.

## Brief dispositions

| Point | What was done | Where | Evidence |
|---|---|---|---|
| 1 | Cut bound practice, including dry-run, and removed its exclusive tests. A supplied binding without `--real` reaches the existing exit 2 `REFUSED: REAL_BINDING_MISMATCH` before practice dispatch. | `scripts/stage_release.py:800–819`, delta | `r1_cli_real.py`: 42 parsed bound practice writes refused, roots unchanged. |
| 2 | Kept the read-only status, exact checks and parser. Removed `placement` from the factory and fixture calls. The kept practice pointer reader drops the bound branch at `scripts/stage_release.py:246–257`, retaining the manifest lineage check before opening the target. The kept `stream_paths` at :188 inlines the removed `_paths_at` into the byte-identical HEAD body. | `scripts/stage_release.py:81–105,142–177,188–240,246–342,800–810` | The source-block comparison exited 0. Ten blocks match lg06 byte for byte, including `_real_status`, `_read_real_pointer`, `_published_before`, `_unique_pointer_fields`, `_isolated_file`, `_check_version_file`, `_check_stream_files` and the parser. The class matches after subtracting only `placement`. U3 exited 0, 41 passed. |
| 3 | Restored main's practice writer bodies and their helpers. | `scripts/stage_release.py:345,383–794` | Empty function diff against HEAD and K3 exit 0, 13 passed. `p0_parity.py` is NOT CHECKED, outside the clone. |
| 4 | Compared return code and both output streams for every case of both available probes. | Status comparison table below | 68 candidate cases and 404 explicit-real invocations matched. `p4_status.py` and `g1_good.py` are NOT CHECKED, outside the clone. |
| 5 | Carried over §8's caller table verbatim, recorded the residual limits, and corrected or retired the old READY claims. | Caller and limits below | `ATTACK_l038a.md:159–174,222–240,265–281` and final `scripts/stage_release.py:301–331,800–819`. |
| 6 | Mapped each surviving fault to its retained test or coverage gap. | Planted-fault table below | `ATTACK_l038a.md:176–209`, `inputs_launcher/attack/out/m1_{R,P,L}.txt`, and the 41 passing retained U3 cases. No new test was written. |

## Cut table

| Part | Out or kept | Why |
|---|---|---|
| `RealStreamBinding`, `verify_root` | Kept | Status uses trusted root, lineage and root digests. |
| `placement` | Out | The keyword had no effect beyond validation. |
| `_read_real_pointer`, `_real_status`, `_published_before` | Kept | Real status and its earlier-publication refusal. |
| Duplicate fields and look-alike names | Kept | The manifest and named version checks are part of status admission. |
| `--real`, real write refusal, early command-line refusal and parser placement, `--re` | Kept | Preserves the existing explicit-real entry, its refusals and release abbreviation. |
| `_isolated_file`, `_check_version_file`, `_check_stream_files` | Kept | Status still scans the stream files and rejects linked files. |
| Practice lineage check before data-file open | Kept | Refuses a real lineage before following its version path. |
| `_bound_fd`, `_practice_*`, `_check_practice_input`, `_open_practice_input`, `_read_practice_version`, `_temporary_output`, `_within`, `_paths_at` | Out | Bound practice dispatch is gone. |
| Bound practice writer branches, bound notice append and bound release-record handling | Out | Main's practice writers handle their existing notice and release records. |
| U3 suite | Kept in part | 41 of 82 cases remain. The 41 removed cases exercise deleted practice behavior or placement. |

## Practice parity and tests

The unified diff of the following 13 extracted function bodies against `git show HEAD:scripts/stage_release.py` is empty (exit 0, 0 bytes in `/tmp/lh06.kBda9P/practice-functions-vs-HEAD.diff`).

```text
do_stage  do_release  do_dry_run  _write_new_file  _replace_file
_append_line  _release_lines  _reconcile_release_record  _vault_reader
_vault_path  _release_checks  _load_delay  _keys_of
```

The retained lineage-before-open change is in `read_pointer`. Its result can differ from HEAD when both lineage and target are bad. The archived p0 comparison reported a message difference for that ordering and equal output file bytes (§10). No p0 code was available to execute locally.

| Command or run | Red | Green |
|---|---|---|
| `python3 -B -m pytest -p no:cacheprovider -q tests/test_stage_release_u3.py` on cx-lg06 | 0 failed | Exit 0, 82 passed |
| Same command on cx-lh06 | 0 failed | Exit 0, 41 passed |
| `K3_SELFTEST_DIR=/tmp/lh06.kBda9P/k3-final-fixtures python3 -B -m pytest -p no:cacheprovider -q tests/test_stage_release_k3.py` | 0 failed | Exit 0, 13 passed |

Red-before-fix does not apply to this round because it added zero test cases. Test commands used CPU-only settings, `ulimit -v 5859375`, and one suite at a time. The first launch with `python` exited 127 before any test ran. K3 passed once with its default in-clone synthetic output tree, which was moved to scratch, then passed again with the explicit temporary directory. No test was killed for memory.

## Status comparison

The before and after commands used `python3 -B /tmp/lh06.kBda9P/capture.py lg|lh "$PWD" /tmp/lh06.kBda9P placement|no-placement` (each exited 0). The scratch recorder captured the existing probe cases one at a time, including the candidate time cases normally quiet and the eight process calls. For Python calls it used the probe's existing stdout/stderr trimming. For cx-lh06 it called the binding factory without the removed keyword. The recorder also moved r1's overridden dummy root under its temporary fixture on both sides. A shared fixture directory initially skewed one hard-link case because c2 skips already existing backup names. The final after run used a fresh fixture directory at the same path.

| Attack probe | Before | After | Comparison |
|---|---|---|---|
| `p4_status.py` | Archived status text and codes in `inputs_launcher/attack/out/p4_status.txt` | NOT CHECKED, outside the clone | No runtime comparison. The status source comparison passed. |
| `g1_good.py` | Archived status text and codes in `inputs_launcher/attack/out/g1.txt` | NOT CHECKED, outside the clone | No runtime comparison. The status source comparison passed. |
| `c2_cand.py` | 68 cases, 45 exit 0 and 23 exit 2 | 68 cases, 45 exit 0 and 23 exit 2 | 68/68 code, stdout and stderr tuples identical. |
| `r1_cli_real.py` | 396 explicit-real Python calls and 8 process calls, all refused | Same | 404/404 real tuples identical (260 exit 2, 144 parser exit 2). Another 90 practice tuples matched. The 42 parsed bound practice writes stayed at exit 2 and changed from `REFUSED: STREAM_ISOLATION` to `REFUSED: REAL_BINDING_MISMATCH`. Synthetic root checks passed throughout. |

## Caller contract

A caller must use Python: `stage_release.main(["--root", R, "--stream-id", S, "--real"], real_binding=B)`.

| Exit | Text | Meaning |
|---|---|---|
| 0 | `[dry-run] verified current; no candidate` | current version is sound |
| 0 | `[dry-run] candidate equals current` | already released |
| 0 | `[dry-run] staged-<time>Z pending` | sound successor of current |
| 2 | `REAL_LINEAGE`, `REAL_LINEAGE_UNPROVEN` | other lineage; not a proven successor |
| 2 | `NOT_A_VERSION_NAME`, `REAL_STATUS_INVALID`, `STREAM_ISOLATION` | damage, bad content, earlier time or linked file; not told apart |
| 2 | `REAL_BINDING_MISMATCH`, `REAL_STATUS_SOURCE`, `REAL_WRITES_DISABLED`, `REAL_DISABLED` | wrong use |

As in attack §8, `R` must match the binding spelling. A link or `..` is refused. See `scripts/stage_release.py:310–315`.

## Planted faults

Catches are the attack's recorded mutation results mapped to the retained cases of `tests/test_stage_release_u3.py`. This round ran the retained suite normally, without replanting faults. The source of each mutation is `inputs_launcher/attack/probes/m1_faults.py`.

| Fault | Retained test or gap |
|---|---|
| R36, time: precision ignored | `test_round2_timestamp_precision[.500000--0]` |
| R37, time: always whole seconds | `test_round2_timestamp_precision[.500001-.500000-2]` |
| R38, time rule dropped | `test_bound_candidate_validation[early-REAL_STATUS_INVALID]` |
| R39, --re no longer means --release | `test_round2_release_abbreviation` |
| R41, whole-dates rule back | `test_round2_single_session_successors[additions0]` |
| P01, real writes not refused | `test_bound_real_status_hides_identity_and_writes_nothing` |
| P02, root or stream mismatch ignored | `test_binding_admission[root]` |
| P03, verify_root ignores the folder number | `test_binding_admission[inode]` |
| P04, real lineage not compared | `test_bound_candidate_validation[lineage-REAL_LINEAGE]` |
| P05, predecessor and old rows not checked | `test_bound_candidate_validation[no_predecessor-REAL_LINEAGE_UNPROVEN]` |
| P06, records not checked | `test_bound_candidate_validation[records-REAL_STATUS_INVALID]` |
| P07, order not checked | `test_bound_candidate_validation[order-REAL_STATUS_INVALID]` |
| P08, endpoints not checked | `test_bound_candidate_validation[endpoints-REAL_STATUS_INVALID]` |
| P09, manifest fields not checked | Uncaught in the attack. |
| P10, candidate not tied to current | `test_bound_candidate_validation[other_predecessor-REAL_LINEAGE_UNPROVEN]` |
| P11, status prints the full name | `test_real_status_pending_and_bad_manifest` |
| P12, --source with --real accepted | `test_round2_real_source_refused` |
| P13, repeated names accepted | `test_bound_candidate_validation[duplicate-REAL_STATUS_INVALID]` |
| P14, look-alike names accepted | `test_bound_candidate_validation[lookalike-REAL_STATUS_INVALID]` |
| P15, candidate equal to current not seen | `test_round2_equal_candidate` |
| P16, status does not check the files | `test_bound_status_checks_target_after_scan` |
| P17, real pointer may be a link | Uncaught in the attack. |
| P18, real version may be a link | Uncaught in the attack. |
| P19, digests not frozen | `test_round2_binding_copies_digest_set` |
| P21, lock files not checked | Uncaught in the remaining suite. The prior catch `test_round2_lock_requires_regular_file` exercised bound practice only. |
| P28, practice lineage check dropped | `test_practice_refuses_real_lineage_before_target_read` |
| P29, unproven chain named as damage | `test_bound_candidate_validation[no_predecessor-REAL_LINEAGE_UNPROVEN]` |
| P30, error text printed | `test_real_status_pending_and_bad_manifest` |
| P31, real without a binding falls to practice | `test_explicit_real_defaults_to_refusal[--stage]` |
| N04, required file may be missing | Uncaught in the attack. |
| N26, equal time refused | `test_round2_timestamp_precision[.500000--0]` |

## Limits and corrected record

- A killed bound practice write locking its stream is retired with bound dispatch (`scripts/stage_release.py:811–816`, attack BREAK 1).
- An earlier publication time is refused at the shared timestamp precision (`scripts/stage_release.py:324–342`, `scripts/make_loop_workspace.py:503`, c2).
- A hard-linked backup can cause `STREAM_ISOLATION` (`scripts/stage_release.py:220–239`, c2).
- The known-log link race documented for bound practice is retired with bound dispatch (`scripts/stage_release.py:811–816`, attack §2).
- The bound-practice pointer and version diagnostic claim is withdrawn with that path (`scripts/stage_release.py:246–257,811–816`, attack §13).
- A status refusal code can cover several causes and omit the file name (`scripts/stage_release.py:803–810`, attack GAP 5).
- A draw left out by mistake looks like a cancelled draw (c2, last two candidate cases).
- Status is not one snapshot. `pending` may be out of date when release occurs between the current and candidate reads (`scripts/stage_release.py:313–331`, archived g1).
- A remade root can reuse the directory number, and a root can be swapped after its check (`scripts/stage_release.py:169–177,313–315`, attack GAP 7).
- The command line has no binding provider (`scripts/stage_release.py:98–105`, U3 CLI test and r1).
- `candidate_status(root)` returns the full unreleased candidate name (`scripts/stage_release.py:355–379`).
- Surviving uncaught faults are P09, P17, P18, P21 and N04 (planted-fault table).
- Real `--stage` and `--release` remain refused (`scripts/stage_release.py:301–307`, U3 and r1).

The earlier READY's N07 claim was incorrect. The attack found P22 passed with that check removed. The cited N16 tests likewise passed without the R24 check. Both claims and their bound-practice tests are retired. The attack reran the earlier BREAK 1–3 probes and found 1 and 2 fixed and 3 partly fixed on lg06. This cut removes their bound-practice path, including the newly reported kill issue. See `ATTACK_l038a.md:99–113,222–240`.

## READY

Hand-land only `scripts/stage_release.py` and `tests/test_stage_release_u3.py`. The clone-only instructions and launcher inputs are excluded from the patches. The patch-chain check exited 0 for the following operations.

A separate check loaded the full base tree into a temporary index with `git read-tree c7f34e3` and ran `git apply --cached --check package_lh06.diff` (exit 0).

1. Run `git apply --check package_lh06.diff` against untouched HEAD copies of the two affected paths, apply it, then compare both files with the build using `cmp`.
2. Return the scratch paths to HEAD with `git apply -R package_lh06.diff`, apply lg06, run `git apply --check delta_since_lg06.diff`, apply the delta and compare both files with the build using `cmp`.

Input SHA-256 values from `sha256sum` (exit 0).

```text
640317f2783bc41ad199833b2d7e2f2c4ee32e7a850974a4423366ab5cbf0b5b  inputs_launcher/pkg/package_lg06.diff
b13288bdbad5f5fb4dca799375c0b17b4dc6361a4400d4b58d84c40fbdc39ca8  inputs_launcher/pkg/READY_lg06.md
50baf4c0f8795c204964a08625b6244ef34a33d29cc0abcec27f1ca930e801ab  inputs_launcher/attack/ATTACK_l038a.md
2a5af63ed1009b7d0c676c69576f50aa67cd6fd90a3af039f1992ebd56b91530  inputs_launcher/attack/probes/common.py
8ae69f67624bb47f4e0d584c9baa00ddbc26160dd3b12029c77445d30ecad785  inputs_launcher/attack/probes/c2_cand.py
aeafc342eac1a57fdae7ead49a14f06caf4e9e2a22b31b4c7ac05171bc8d62ab  inputs_launcher/attack/probes/r1_cli_real.py
1c81d8864273338edecac1ab4fc91499568f66ef535156fceb47786b81cc5f64  inputs_launcher/attack/probes/m1_faults.py
60f575d1462bbcd57ab307ac5370f099977b9f67619a830eb950f77d50d7a404  tests/test_stage_release_k3.py
5ffbc6d55fa3e3635d627d5a55e1d676d38d0bef406bcccfefc62aff676ad82d  CLAUDE.md
```

Build and patch SHA-256 values follow. `SHA256SUMS` also records the digest of this READY. Self-digests are excluded.

```text
bd5c1ace77086ef4f76739ffec43eebd66e8e66b6ff0151458ff016235252f1c  scripts/stage_release.py
02b24cf69c08bcb485fe5df300fa012d5e5802e3c28839da66c3660c5191331a  tests/test_stage_release_u3.py
085a2ec7506a7d856694c5f0f8d54c1775a8c3d54682ed23528d23cc738b5a4a  docs/drafts/m1_item6_cut_20261224/package_lh06.diff
0a74885f31047b8338178a6b9d3f9df43e873dfa6fb21f59479c20bdb34d0c30  docs/drafts/m1_item6_cut_20261224/delta_since_lg06.diff
```
