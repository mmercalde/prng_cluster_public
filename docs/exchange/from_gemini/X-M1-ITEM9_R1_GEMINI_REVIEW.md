# X-M1-ITEM9 · R1 · GEMINI REVIEW

Filed by `scripts/gemini_relay.py` from Gemini's answer, unedited below the line. Not binding; holds nothing (owner ruling, 2026-11-26).

- Reviewer: Gemini `gemini-4-hydrogen-xhigh`, Antigravity CLI, mode `plan`, read-only on a copy
- Date: 2026-12-24 13:43 PST
- Request: `docs/exchange/to_gemini/X-M1-ITEM9_R1_ALPHA_REVIEW_REQUEST_dataset_record.md` (sha256 `7c13da6e5000584f27a404d41f69662547edd82b7b7de846ea07b5e13c7b18d7`)
- Copy reviewed: working tree at HEAD `4128f4ff68dca2a3605b6c1185b99bd9288fb284` with 9 uncommitted or untracked entries, 4835 files; left out: `docs/exchange/from_beta/`, `docs/exchange/from_gemini/`, `docs/exchange/LEDGER.md`, `docs/exchange/DEFERRED.md`, `docs/exchange/GEMINI_LEDGER.md`
- Owner approval (from the request): Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- Run: conversation `53443f77-b1be-4a3b-a542-1cb227c98c3b`, 456 s, tokens 557657, commands run 15, denied actions 0
- Copy changed during the run: no

---

### 1. Positions table

| Question | Position | Severity |
|---|---|---|
| Q1 | NO OBJECTION | — |
| Q2 | NO OBJECTION | — |
| Q3 | SUGGESTION | — |
| Q4 | NO OBJECTION | — |
| Q5 | SUGGESTION | — |
| Q6 | NEEDS EVIDENCE | — |

---

### 2. Reasoning

#### Q1 — NO OBJECTION
Size, sha256, and record count come from the same read on every route:

- **Directly named files** (`resolve_dataset_path` case 2 at `miner/dataset_authority.py:903`, `:911`; case 3 and unpublished alias at `miner/dataset_authority.py:945-952`; helper `_read_direct_identity` at `miner/dataset_authority.py:260-267`): opens `path` once in binary mode (`miner/dataset_authority.py:261`).
  - With `verify_record_count=True`, `data = f.read()` (`miner/dataset_authority.py:266`) captures one byte sequence in memory; `len(data)` (`miner/dataset_authority.py:267`), `_sha256_bytes(data, path)` (`miner/dataset_authority.py:234-237`), and `_count_records_bytes(data, abs_path)` (`miner/dataset_authority.py:240-243`, `:911`, `:952`) all read that same `bytes` object.
  - With `verify_record_count=False`, `_SizedRead(f)` (`miner/dataset_authority.py:246-257`, `:263-265`) counts `len(chunk)` on the exact chunks fed to `_sha256_stream` (`miner/dataset_authority.py:199-203`) and sets `record_count` to `-1`.
- **Pointer route** (`_frozen_from_pointer_manifest` at `miner/dataset_authority.py:655-688`, with `_open_named_version` at `miner/dataset_authority.py:711-747`): opens `target` once with `O_RDONLY | O_NONBLOCK` (`miner/dataset_authority.py:730`), checks `os.fstat(fd).st_mode` is regular before reading (`miner/dataset_authority.py:740-742`), checks `opened_size = os.fstat(f.fileno()).st_size` against `claimed_size` (`miner/dataset_authority.py:656-663`), reads `data = f.read()` from that same open descriptor (`miner/dataset_authority.py:664`), re-checks `len(data) != claimed_size` (`miner/dataset_authority.py:666-671`), and computes `actual_sha = _sha256_bytes(data, target)` (`miner/dataset_authority.py:672`) and optional `actual_records = _count_records_bytes(data, target)` (`miner/dataset_authority.py:681-688`) from `data` (`miner/dataset_authority.py:690-708`).
- **Swap timing**:
  - *Rename (`os.replace`) before open*: the open binds to the replacement inode, so size, digest, and count all describe the replacement.
  - *Rename between open and read, or during read*: the open file descriptor remains bound to the original inode while the directory entry moves, so `fstat`, `f.read()` / `_SizedRead`, digest, and count all describe that same original inode.
  - *In-place rewrite before open*: reads the rewritten inode coherently.
  - *In-place rewrite between open and read, or during read*: both `fstat` and `f.read()` / `_SizedRead` act on the same inode. Concurrent in-place writes can still yield spliced bytes inside that one read (already recorded as stated limit 1), but `size_bytes`, `sha256`, and `record_count` still describe that exact captured byte sequence, and on the pointer route `actual_size != claimed_size` (`miner/dataset_authority.py:667`) and `actual_sha != manifest_sha` (`miner/dataset_authority.py:673`) reject any mismatch against the manifest.

#### Q2 — NO OBJECTION
No good regular dataset file is refused, and no bad dataset file is accepted, relative to main:

- `_count_records_bytes` (`miner/dataset_authority.py:240-243`) wraps `io.BytesIO(data)` in `io.TextIOWrapper(...)` using the same default encoding, error mode, and universal newlines as `open(path, "r")` in `count_records` (`miner/dataset_authority.py:218-220`) and calls `_count_records_stream` (`miner/dataset_authority.py:222-231`), so decode/JSON/array-type errors and counts match main.
- On an explicit version file (`miner/dataset_authority.py:903-911`), `_read_direct_identity` returns `data` unparsed so the filename `digest12` check (`miner/dataset_authority.py:904-910`) still precedes `_count_records_bytes` (`miner/dataset_authority.py:911`).
- On the pointer route (`miner/dataset_authority.py:655-688`), moving the size probe after `_open_named_version` (`os.fstat(f.fileno()).st_size` at `miner/dataset_authority.py:656-663`) checks the exact regular-file `st_size` as `os.path.getsize`, and `:666-671` additionally catches an in-place length change before hashing.
- Only already-damaged or special-file cases change output/error wording from main:
  - **GAP-1**: when a pointer names an unopenable (`0o000`) regular file AND its manifest `size_bytes` is wrong, `_open_named_version` (`miner/dataset_authority.py:655`, `:730-738`) raises `PermissionError` before the size check (`miner/dataset_authority.py:656-663`), changing Case 1 from `DatasetIdentityError` to raw `PermissionError` and Case 2 from `refused_as_manifest` to `check_error` (`miner/dataset_authority.py:832`).
  - **NIT-1** (recorded status): when a pointer names a non-regular file (directory, FIFO, socket, device) with a mismatched `size_bytes`, `_open_named_version` (`miner/dataset_authority.py:722-729`, `:736-742`) refuses it with `"not a regular version file"` instead of size text; Case 1 class (`DatasetIdentityError`) and Case 2 status (`refused_as_manifest`) are unchanged.
  - **NIT-2** (recorded status): when a directly named FIFO gets a writer, `_read_direct_identity` (`miner/dataset_authority.py:261`) opens it once and records the bytes actually read rather than `0` from `os.path.getsize` (with no writer it still blocks at `:261`, accepted F2 limit L6).

#### Q3 — SUGGESTION
- **What goes wrong / who reads GAP-1**:
  1. *Case 2 status word* (`miner/dataset_authority.py:818-838`): no production code outside `miner/dataset_authority.py` reads `beside_pointer_status` (only `FrozenDataset.to_provenance` at `miner/dataset_authority.py:382-386`, `run_provenance_record` at `miner/dataset_authority.py:1553`, and `write_run_provenance` at `miner/dataset_authority.py:1580-1595` serialize it to JSON). When `_open_named_version` (`miner/dataset_authority.py:655`) raises `PermissionError`, `_classify_beside_pointer` (`miner/dataset_authority.py:832`) records `BESIDE_POINTER_CHECK_ERROR` (`"check_error"`) with `manifest_sha256=None`, `manifest_path=None`, and `beside_pointer_sha256=pointer_sha` — consistent with F2's existing rule for unreadable regular files (`miner/dataset_authority.py:298-305`).
  2. *Case 1 / alias raw `PermissionError`*: main already raised raw `PermissionError` from `resolve_pointer` when an unreadable (`0o000`) regular target had matching `size_bytes` (recorded as a stated limit in row B182 at `docs/TODO_CONSOLIDATED.md:485`, pinned at `tests/test_f2_r2_check_error.py:190-198`). GAP-1 adds the wrong-`size_bytes` case to that behavior. Caller effects:
     - `scripts/provision_dataset_fleet.py:73-79`: catches only `D.DatasetAuthorityError` (`scripts/provision_dataset_fleet.py:75`), so raw `PermissionError` bypasses `:76-78` (`RESULT: FAIL`) and exits 1 with an unhandled traceback.
     - `scripts/stage_release.py:246-257` (`read_pointer`): catches only `DatasetAuthorityError` (`scripts/stage_release.py:256`), so raw `PermissionError` escapes `read_pointer`, but `_run` catches `(ValueError, OSError)` at `scripts/stage_release.py:824-826` (`REFUSED: PermissionError: ...`) and returns `EXIT_REFUSED` (`2`, `scripts/stage_release.py:79`). (`candidate_status` at `scripts/stage_release.py:369-370` has no `try`.)
     - `scripts/stage_release.py:289` (`_read_real_pointer`): has no `try`; `_real_status` (`scripts/stage_release.py:304`, `:308`) is caught by `_run` (`scripts/stage_release.py:806-808`), which catches both `DatasetAuthorityError` and `OSError` and returns identical `REFUSED: REAL_STATUS_INVALID` and exit `2`.
     - `agents/watcher_loop.py:1252`, `:1526`: neither `_freeze` nor `pin` nor `main_entry` (`agents/watcher_loop.py:2182-2211`) catches `DatasetAuthorityError` or `OSError`, so both propagate identically.
     - `chapter_13_diagnostics.py:252`: has no `try`; in `main()` (`chapter_13_diagnostics.py:1599-1614`), neither `DatasetIdentityError` nor `PermissionError` matches `FileNotFoundError` (`:1599`) or `ValueError` (`:1602`), so both hit `except Exception` (`:1605`) and exit `99`; in `chapter_13_orchestrator.py:442`, `Daemon` catches `Exception` (`:732`) and continues polling.
     - *Callers omitted from Q3*: `window_optimizer.py:2641` catches only `(_dsauth.DatasetAuthorityError, _DatasetProvErr)` (so raw `PermissionError` crashes with a traceback instead of `parser.error("DATASET_AUTHORITY_P0_5: ...")`, exit `2`); `agents/watcher_agent.py:2844` (Steps 1–6) catches only `(_dsauth.DatasetAuthorityError, _P05ProvErr)` (so raw `PermissionError` escapes `run_step` instead of returning `blocked_by="dataset_authority_p0_5"`, unlike Step 0 at `agents/watcher_agent.py:1498-1499` which catches `Exception`). `daily3_scraper.py:137-155` and `preflight_check.py:946-950` catch `Exception`.
- **Concrete input**: a pointer manifest whose `size_bytes` does not match the target file's byte length, pointing to an existing regular version file with mode `0o000`.
- **Confidence**: high.
- **Smallest fix (in words)**: make no code change here (fixing it via pre-open `getsize` reintroduces a path-stat race, and catching `PermissionError` in `_open_named_version` breaks F2 tests at `tests/test_f2_r2_check_error.py:190-198` and overlaps row B182 at `docs/TODO_CONSOLIDATED.md:485`); instead, add one line to the stated limits in `docs/drafts/item9_gemini_r1_20261224/READY_lb09.md` (and row B181/B182 at landing) documenting GAP-1.

#### Q4 — NO OBJECTION
- **Nothing is left open**: `_read_direct_identity` uses `with open(path, "rb") as f:` (`miner/dataset_authority.py:261`); `_frozen_from_pointer_manifest` uses `with _open_named_version(target, pointer_path) as f:` (`miner/dataset_authority.py:655`), where `_open_named_version` (`miner/dataset_authority.py:730-747`) closes `fd` (`os.close(fd)` at `:745`) on any error or non-regular refusal before `os.fdopen`; `_sha256_bytes` uses `with io.BytesIO(data) as stream:` (`miner/dataset_authority.py:235`); `_count_records_bytes` uses `with io.TextIOWrapper(io.BytesIO(data)) as text:` (`miner/dataset_authority.py:242`, which closes both wrapper and `BytesIO`); `_read_pointer_manifest_once` (`miner/dataset_authority.py:466`) and `_classify_beside_pointer` (`miner/dataset_authority.py:769`) both use `with open(..., "rb") as f:`.
- **Read counts**: Case 1 (`resolve_pointer` / alias) and Case 3 / unpublished alias each open and read the dataset file once. In Case 2 (`resolve_dataset_path` on an explicit version file with a beside pointer), `abs_path` is read once at `miner/dataset_authority.py:903` to establish `FrozenDataset.size_bytes`, `sha256`, and `record_count`, and the pointer's named file is read once by `_frozen_from_pointer_manifest` at `miner/dataset_authority.py:818` (`:655`, `:664`) to classify the beside pointer (`:836`); this second read does not alter `FrozenDataset`'s identity fields (`:926-928`) and is an existing F2 limit (L2, recorded in `docs/drafts/item9_gemini_r1_20261224/READY_lb09.md:27`).
- *Minor observation*: on the pointer route (`miner/dataset_authority.py:664-688`), `data = f.read()` (`:664`) buffers the whole file in memory even when `verify_record_count=False` (unlike `_read_direct_identity` at `miner/dataset_authority.py:262-265`), though it still reads the descriptor from disk only once.

#### Q5 — SUGGESTION
The retargeted tests in `tests/test_f2_r3_lookup.py` and `tests/attack_s440a/test_s440a_f2_attack2.py` and most of `tests/test_b181_dataset_single_read.py` compare what they claim, but two checks in `tests/test_b181_dataset_single_read.py` have defects:

- **Defect 1 (vacuous size check in `test_same_inode_rewritten_after_read`)**:
  - *What goes wrong*: `tests/test_b181_dataset_single_read.py:125` pads `OLD` (`b"[1]"`, 3 bytes) to `len(NEW)` (`b"[20, 30]"`, 8 bytes), and `tests/test_b181_dataset_single_read.py:134` asserts `frozen.identity_key() == (str(path), _sha(padded_old), len(NEW), 1)`. Because `len(padded_old) == len(NEW) == 8` by construction, the `size_bytes` element compares `8 == 8` regardless of whether `size_bytes` came from the pre-read file or from a post-read `os.path.getsize` on `NEW` (only `sha256` and `record_count` distinguish `padded_old` from `NEW`).
  - *Concrete input*: a mutant of `resolve_dataset_path` Case 3 (`miner/dataset_authority.py:945-951`) that restores `size_bytes=os.path.getsize(abs_path)` after `sha256` still passes `test_same_inode_rewritten_after_read`.
  - *Confidence*: high.
  - *Smallest fix (in words)*: do not pad `OLD` to `len(NEW)` (since `Path.write_bytes` overwrites via `O_TRUNC` and preserves `st_ino` across differing lengths), and assert `len(OLD)` (3) instead of `len(NEW)` (8) in `identity_key()`.
- **Defect 2 (overly broad exception regex in `test_pointer_refuses_size_mismatch_after_open`)**:
  - *What goes wrong*: `tests/test_b181_dataset_single_read.py:217` asserts `pytest.raises(da.DatasetIdentityError, match="manifest claims")`, which matches all three `DatasetIdentityError` checks in `_frozen_from_pointer_manifest` (`miner/dataset_authority.py:660-661`, `:669-670`, `:686-687`). Only `assert hits == [1]` (`tests/test_b181_dataset_single_read.py:219`) shows `:658` passed and `record_count=1` matches `OLD`, leaving the assertion string itself unable to distinguish `:669-670` from `:660-661` or `:686-687`.
  - *Concrete input*: removing `record_count=1` alignment (or triggering `:686-687` instead of `:669-670`) still satisfies `match="manifest claims"`.
  - *Confidence*: high.
  - *Smallest fix (in words)*: narrow the `match=` pattern at `tests/test_b181_dataset_single_read.py:217` to require `f"read {len(OLD)} bytes, manifest claims {len(NEW)}"` so only `miner/dataset_authority.py:669-670` matches.
- **Other changed tests**: `tests/test_f2_r3_lookup.py:135`, `:149-174`, `:177-221` and `tests/attack_s440a/test_s440a_f2_attack2.py:272-294` compare exact call counts, exact EIO instances/fds, and exact post-swap digests/lengths (`len(original) != len(other)`).

#### Q6 — NEEDS EVIDENCE
- **Why `NEEDS EVIDENCE`**: Zero tests have been run on the base `4128f4ff68dca2a3605b6c1185b99bd9288fb284` (`docs/drafts/item9_gemini_r1_20261224/READY_lb09.md:214-226` had `0 collected, 0 passed, 0 failed` because `systemd-run --user --scope` failed). The attacker `l013a` ran on `b6f5e60` only, omitting the 3 post-`b6f5e60` files referencing `dataset_authority`, the 12 suites on `docs/PROOF_CORE_LIST.md:17-30` that do not name `dataset_authority`, and 7 suites in its own inventory (`docs/drafts/item9_gemini_r1_20261224/ATTACK_l013a_item9.md:114-121`).
- **What the landing proof must run on `4128f4ff68dca2a3605b6c1185b99bd9288fb284`** (`CLAUDE.md:425-436`):
  1. **Proof tree requirements**: a full git clone containing commit `f7546c4` (`tests/attack_s440a/test_s440a_f2_attack2.py:60-65`), with the package committed locally in `NEW` so `git status` / `git diff` gates (`tests/test_s172_phase4_coordinator.py`, `tests/test_s172_threshold_propagation.py:586`) evaluate cleanly.
  2. **Targeted suites referencing any changed path**: all test suites among the 59 `.py` files under `tests/` matching `dataset_authority` or changed test paths — READY's 56 files (`docs/drafts/item9_gemini_r1_20261224/READY_lb09.md:235-290`, excluding the 12 non-suite helpers/probes/fixtures when not collected as tests) plus the 3 newer files (`tests/test_stage_release_u3.py`, `tests/test_dataset_release.py`, `tests/test_b35_step2_pin_default.py`) — each in pytest or script form (`CLAUDE.md:429`), including the 6 previously unfinished/skipped CPU suites (`tests/test_discovery_boundary.py`, `tests/test_step1_b123_published_trial_config.py`, `tests/test_hash_policy_b1_b6.py` in full, `tests/test_grading_link.py`, `tests/test_ll6_inference_bundle.py`, and `tests/test_step0_trse_repair.py` which reads the main tree at `:51`). Run in `NEW` against cached `BASE` (rerunning any uncached red in both, `CLAUDE.md:431-436`).
  3. **Core list (`docs/PROOF_CORE_LIST.md:17-30`)**: all 14 suites (including the 12 not in the 59 above), specifically running `scripts/todo_landing_check.py` in `NEW` once `docs/TODO_CONSOLIDATED.md` is updated for the landing (`scripts/todo_landing_check.py:13-17`, `CLAUDE.md:434-436`).
  4. **Owner's live-dataset harness**: `tests/test_s172_phase6_p05_dataset_authority.py` in script form (`tests/test_s172_phase6_p05_dataset_authority.py:24`, `:27`, `:695-705`; optionally `--fleet` if rigs are on), checking the live pointer/alias and Gate 31.
  5. **Hand landing and rig parity**: owner hand-lands `miner/dataset_authority.py` (`scripts/owner_land.py:87`), then deploys the exact landed bytes to all three rigs and passes `scripts/gate12_parity_gate.py` (`scripts/gate12_parity_gate.py:179`) before the next governed GPU run.

---

### 3. Non-vacuity

- `tests/test_b181_dataset_single_read.py` (10 test executions across 6 functions):
  - `test_replacement_after_direct_read` (`:85-106`, 3 parametrized items: `explicit_version`, `explicit`, unpublished alias): compares `hits == [OLD]` (1 item), `path.read_bytes() == NEW` (1 byte string, len 8), `frozen.identity_key()` against `(path, _sha(OLD), len(OLD)=3, 1)` (4 fields distinguishing `OLD` from `NEW` len=8, count=2), plus 6 metadata fields. Non-vacuous.
  - `test_count_off_streams_replacement_without_parsing` (`:109-120`, 1 item): fails test if `_count_records_stream` is called; compares `hits == [OLD]` (1 item) and `frozen.identity_key()` against `(path, _sha(OLD), len(OLD)=3, -1)` (4 fields). Non-vacuous.
  - `test_same_inode_rewritten_after_read` (`:123-134`, 1 item): compares `hits == [padded_old]` (1 item), `path.stat().st_ino == inode` and `path.read_bytes() == NEW` (2 checks), and `frozen.identity_key()` against `(path, _sha(padded_old), len(NEW)=8, 1)` (4 fields). **Vacuous size comparison**: because `padded_old` is padded to `len(NEW)` at `:125`, the 3rd field (`size_bytes == len(NEW)`) compares nothing about whether size came from pre-rewrite or post-rewrite bytes; only `sha256` and `record_count` compare old vs new.
  - `test_run_freezes_the_read_identity` (`:137-159`, 2 parametrized items: `freeze`, `run_start`): compares `hits == [OLD]` (1 item), `da.get_frozen_dataset() is frozen` (1 identity check), and `frozen.identity_key()` against `(path, _sha(OLD), len(OLD)=3, 1)` (4 fields). Non-vacuous on single-read freeze (uses missing provisioning manifest and `write_provenance=False`, so does not exercise fleet verification).
  - `test_pointer_size_comes_from_checked_open` (`:180-199`, 2 parametrized items: `verify_count=True`, `False`): compares `hits == [str(target)]` (1 item) and `frozen.identity_key()` against `(target, _sha(NEW), len(NEW)=8, count)` (4 fields, `count` = 2 or 13). Non-vacuous (pre-open disk file holds `OLD` len 3 != 8, so main fails before `_open_named_version`).
  - `test_pointer_refuses_size_mismatch_after_open` (`:202-219`, 1 item): compares `DatasetIdentityError` matching `"manifest claims"` and `hits == [1]` (1 item). **Weak regex comparison**: `"manifest claims"` matches all 3 `DatasetIdentityError`s at `miner/dataset_authority.py:660-661`, `:669-670`, `:686-687`; `hits == [1]` proves `:658` passed and `record_count=1` avoids `:685`, so `:667` is what fails here, though the regex alone compares none of the 3 messages apart.
- `tests/attack_s440a/test_s440a_f2_attack2.py:272-294` (`test_gap3_manifest_never_recorded_beside_a_size_from_other_bytes`, 1 item): asserts `len(other) != len(original)` (`3` vs full version length), `hits == [lay["ex"]]` (1 item), `fr.manifest_sha256 == _sha(ptr_bytes)` (1 digest), and `fr.size_bytes == len(original)` (1 length). Non-vacuous (fails on main where `os.path.getsize` returns `3` before `da.open` swaps `other -> original`).
- `tests/test_f2_r3_lookup.py` (changed portions):
  - `test_stat_call_numbering_pinned` (`:135`, `:138-145`, 4 parametrized items): compares `len(calls)` against exact `os.stat` counts `2, 1, 2, 1`. Non-vacuous.
  - `test_injected_eio_at_each_stat_call` (`:149-174`, 6 parametrized items in `STAT_ROWS`): compares `len(calls) >= nth` and 5 fields in `_assert_check_error` (`:119-124`) for 1 status row, or exception class, message regex, `len(calls) == nth`, and `type is OSError` / `errno.EIO` / `not isinstance(..., DatasetAuthorityError)` for 5 raise rows. Non-vacuous.
  - `test_injected_eio_at_explicit_open` (`:177-190`, 1 item): compares `(path, mode) == (lay["ex"], "rb")`, `hits == [lay["ex"]]` (1 item), `ei.value is failure`, and `ei.value.errno == errno.EIO`. Non-vacuous.
  - `test_injected_eio_at_named_file_size_probe` (`:193-221`, 2 parametrized items: `case1`, `case2`): asserts `path == lay["ex"]`, isolates `:656` by registering fd after `real_open` returns, compares 5 fields in `_assert_check_error` (`case2`) or `ei.value is failure` + `errno.EIO` (`case1`), and asserts `len(hits) == 1 and hits == checked_fds` (1 fd). Non-vacuous.
- `docs/drafts/item9_gemini_r1_20261224/READY_lb09.md:214-226`: `compile(..., "exec")` on 4 files checks Python syntax only (compares no runtime behavior); all 5 attempted `pytest` runs printed `0 collected, 0 passed, 0 failed` due to `systemd-run` failure and compared nothing.

---

### 4. Findings

1. **Prior record missed governing documents** (`docs/exchange/to_gemini/X-M1-ITEM9_R1_ALPHA_REVIEW_REQUEST_dataset_record.md:6-44`): The Prior record searched only B181/ITEM9 tokens (`S1`, `S2`) and missed:
   - the three binding contract documents declared in `miner/dataset_authority.py:9-13` (`docs/DATASET_PUBLICATION_SCHEMA_v1.md:72-85`, `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:47-61,78-94`, `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_5_IMPLEMENTATION.md:40-50,115-150`), which establish the joint freeze of sha256/size/record_count and fail-closed size-vs-digest consistency;
   - `CLAUDE.md:425-436` (Proof routine, cited only in Q6, not in `S5` which stopped at `CLAUDE.md:400-401`), `docs/PROOF_CORE_LIST.md:17-30`, and `CLAUDE.md:214-218` (`File hashes are policy`);
   - `docs/TODO_CONSOLIDATED.md:485,488,494` (rows B182, B185, B191, which overlap `miner/dataset_authority.py` and govern raw `PermissionError` in `resolve_pointer`), and `docs/exchange/to_beta/X-F2-POINTER-READ_R2_ALPHA_REVIEW_REQUEST_round3_fixes.md:10-46` / `X-F2-POINTER-READ_R3_ALPHA_REPLY.md:43-59` (not read in `S1`, though governing L9–L13 and `tests/test_f2_r3_lookup.py`);
   - `docs/exchange/GEMINI_RELAY_PROTOCOL.md:21-35` (governs Gemini review approvals and constraints).
2. **Zero test execution on the current base `4128f4ff68dca2a3605b6c1185b99bd9288fb284` and incomplete proof inventory in `READY_lb09.md`**: `READY_lb09.md:214-226` ran no tests; `l013a` ran on `b6f5e60` (`docs/drafts/item9_gemini_r1_20261224/ATTACK_l013a_item9.md:7`), leaving out 7 of READY's 56 files plus the 3 post-`b6f5e60` files (`tests/test_stage_release_u3.py`, `tests/test_dataset_release.py`, `tests/test_b35_step2_pin_default.py`) and 12 non-`dataset_authority` suites on `docs/PROOF_CORE_LIST.md:17-30` (including `scripts/todo_landing_check.py`).
3. **Vacuous `size_bytes` assertion in `test_same_inode_rewritten_after_read`** (`tests/test_b181_dataset_single_read.py:123-134`): `padded_old` is padded to `len(NEW)` (`:125`) and `identity_key()` checks `len(NEW)` (`:134`), so `size_bytes` is unchecked against an in-place post-read `getsize` regression.
4. **Ambiguous exception match in `test_pointer_refuses_size_mismatch_after_open`** (`tests/test_b181_dataset_single_read.py:217`): `match="manifest claims"` matches all three `DatasetIdentityError`s at `miner/dataset_authority.py:660-661`, `:669-670`, and `:686-687` instead of pinning `read 3 bytes, manifest claims 8` (`:669-670`).
5. **Two `DatasetAuthorityError` callers missing from Q3's GAP-1 list (and GAP-1 still absent from `READY_lb09.md`)**: `window_optimizer.py:2641` and `agents/watcher_agent.py:2844` catch only `(DatasetAuthorityError, DatasetProvisioningError)`, so raw `PermissionError` (GAP-1, extending row B182 to wrong-size `0o000` pointer targets) escapes their `DATASET_AUTHORITY_P0_5` handlers as an unhandled traceback (unlike Step 0 at `agents/watcher_agent.py:1498-1499`). `READY_lb09.md` does not yet record GAP-1 in its limits.
6. **Pointer route buffers full file into memory when `verify_record_count=False`** (`miner/dataset_authority.py:664-688`): `_frozen_from_pointer_manifest` runs `data = f.read()` (`:664`) unconditionally even when `_count_records_bytes` will not run (`:681`), unlike `_read_direct_identity` (`miner/dataset_authority.py:262-265`), which streams via `_SizedRead`. On an adversarial in-place grow after `os.fstat` (`:656`), `f.read()` buffers unbounded bytes before `:667` catches the length change.

---

### 5. Not handled

- **Running any tests, scripts, or Python code**: prohibited by review rules; all observations are from static inspection.
- **Host/live state outside this copy**: `/home/michael/miner_staging/`, live `daily3*.json` files, `logs/e2e_session/OWNER_RULING_*.txt`, Kamrui/SER8/rigs, and `compare_records_item9.py` (not included in this copy).
- **Other reviewers' replies and ledgers**: `docs/exchange/from_beta/`, `docs/exchange/from_gemini/`, `LEDGER.md`, `GEMINI_LEDGER.md`, and `DEFERRED.md` (deliberately excluded from this copy).
- **Explicitly out-of-scope items**: Q9-3 (direct FIFO blocking, accepted limit L6), F2 limits L1–L6 and L9–L13, overlapping unlanded rows (B182, B185, B191, item 43), U4 scraper, pipeline execution, and hit rate.
- **Full line-by-line review of all 56 unmodified test files**: checked only via targeted searches for `dataset_authority`, `open`, `fstat`, `getsize`, `_sha256_stream`, and `_count_records_stream`, plus reading the 3 post-`b6f5e60` test files and `tests/test_s172_phase6_p05_dataset_authority.py`.
