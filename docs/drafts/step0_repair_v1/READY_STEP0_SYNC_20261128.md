# READY: Step 0 (TRSE) repair, sync pass (tests brought to the fixed code; test gap 8)

Team Alpha task agent, 2026-11-28. Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-124331-s6e_step0sync` at
`5c0e8d2`. **Nothing committed or pushed. No pipeline, WATCHER or real Step 0/Step 1 run on the main tree. No relay.
No GPU (`CUDA_VISIBLE_DEVICES=""` on every python command), no rigs, no ssh.** The main tree was read only. Its
`daily3.json`, `daily3_current.json` and version file were copied in for the chapter1 suite only, and removed after.
Every dataset in `tests/test_step0_trse_repair.py` is synthetic and never printed. No draw values were printed.

## Prior record

### Searches run

1. Reused, not redone: the Prior record sections of `READY_STEP0_CODE_20261128.md`, `READY_STEP0_FIX1_20261128.md`
   ("Prior record", searches 1-2), `READY_STEP0_TESTS_20261128.md` (searches 1-8), the attack report
   (`/home/michael/tfm_worktrees/sub/20261128-120355-s6c_step0attack/docs/drafts/step0_repair_v1/ATTACK_STEP0_REPAIR_20261128.md`,
   "Prior record") and the design (`/home/michael/tfm_worktrees/_review/step0_design_v1.md:7-70`).
2. Added for this pass, `/bin/grep -rIlE '<pattern>'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
   docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md
   docs/LEADS.md docs/exchange/`, and the main tree's `docs/exchange/`. Patterns: `last_draw`, `explicit_version`,
   `historical_cutoff|cut-off.*frozen|frozen.*cut-off`, `carried_from|legacy_carried`, `step0_landing_refresh`,
   `trse_context_io`, `test_step0_trse_repair`.
   - The only hit was `last_draw` in `docs/exchange/from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md:66`. I read it. It is
     about redacting `first_draw`/`last_draw` in the scraper verifier's failure output, not about this subject.
   - Every other pattern had no hits.
3. `ls` of the main tree's `logs/e2e_session/ | grep -i step0`: `OWNER_RULING_step0_build_20261128.txt` (read,
   items 1-5), `BETA_POSITION_step0_F1_20261128.txt`, `_supplement_`, `OWNER_DIRECTION_step0_before_item6_20261128.txt`.
   The last three were read by s6b; I used its record of them.

### Documents that decide or record this subject

| Doc | Where | What |
|---|---|---|
| (main) `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` | items 1-5 | design as written (F2-A + F3-A), cap 50, four-field landing refresh, Beta after the build |
| design `step0_design_v1.md` | 3.2 item 4, 3.6 items 1-2, 5 | identity compare; partition loader; gates |
| `READY_STEP0_TESTS_20261128.md` | section 4 point 2 ("gap 8"), section 2 | `last_draw` is None on the version path; the gate map |
| `READY_STEP0_FIX1_20261128.md` | "For the test agent first" items 1-6 | entry shape, `legacy_carried_keys`, `CarryResult`, exact params |
| attack report (s6c) | E1, A3, A4, A5, A8, N2 | the breaks the new tests cover |

### Labels

| Item | Label |
|---|---|
| Tests updated to the fixed entry shape, history marker and return value (G6, G6-idem, G6-evict) | ALREADY RECORDED (`READY_STEP0_FIX1` items 1-3) |
| Gap 8: cut-off rule "sha256 and record_count always; cut-off only when both sides have it" (code change in `trse_context_io.py`) | NEW as a code change; the gap is ALREADY RECORDED (`READY_STEP0_TESTS` section 4 point 2) |
| Re-read cut-off used only if the bytes hash to the frozen sha256 | NEW |
| Tests for the landing script, dedup, tag, cap count, lock, exact params | NEW tests of ALREADY RECORDED fixes (`READY_STEP0_FIX1` B1-B5, n1) |
| G9-diff: the partition version guard is kept (design 3.6 item 1 against item 2) | NEW as an open point for the owner; no ruling changed |
| G8 timing fix in the BASE arm | NEW (test fault, not code) |
| Anything that changes a ruling | none |

### Not searched

The host outside the trees under `/home/michael/tfm_worktrees`, `/mnt/scratch` and the main tree; ser8 archives;
the private repository; project files not in the repository (including
`claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`); chat with the owner.

## 1. Set-up

- Copied byte for byte from s6d (`/mnt/scratch/tfm_worktrees/sub/20261128-122026-s6d_step0fix1`, `git status
  --porcelain`, without `data/`): `.gitignore`, `agent_manifests/trse.json`, `agents/watcher_agent.py`,
  `trse_step0.py`, `window_optimizer.py`, `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`,
  `scripts/step0_landing_refresh.py`, `trse_context_io.py`, and the four docs.
- Copied from s6b (`/home/michael/tfm_worktrees/sub/20261128-114534-s6b_step0test`): `tests/test_step0_trse_repair.py`
  and its six files in `docs/drafts/step0_repair_v1/`. No names clashed, and s6b had no fixture files.
- Copy-in sha256 for every file: `sync_copyin_sha256.txt`. Every copied file matches the "after" column of
  `READY_STEP0_FIX1` and section 5 of `READY_STEP0_TESTS`.
- First run, as copied in (`data/step0_sync/run0_asis.log`): 21/23 pass. G6 was red ("0 of 20 carried"; the old
  entry shape). G9-diff was red ("partition path still has its own inline loader / version guard").

## 2. Tests updated to the fixed code (DO 1)

- **G6** (`tests/test_step0_trse_repair.py:911`, edit at `:928`). Carried entries are now found by
  `e["carried_from"]["source"] == "legacy_trse_context"`. These checks are added, and none are dropped:
  - each carried entry, minus `carried_from`, **equals** its old entry exactly;
  - `carried_from` holds `dataset`, `context_dataset_sha256` and `context_generated_utc`, each present and null;
  - `carried_from` has a `record_kind`;
  - the top-level identity keys are still absent;
  - the file has `legacy_carried_keys` with 20 distinct keys.
- **G6-idem** (`:956`). The first carry returns int 20 (`kept 20`, `trimmed 0`). The second returns int 0
  (`already_carried 20`).
- **G6-evict**. The carry after eviction returns int 0.
- **G8** (`:1051`, edit at `:1065`). The BASE arm "real script on an unreadable file exits 1" depended on timing.
  - At BASE, `trse_step0.py:831` calls the context fresh when its mtime is strictly newer than the dataset's, so
    the script never read the bad file.
  - s6b's `/tmp` gave both files the same mtime (green). `/mnt/scratch` did not (red, `rc=0`).
  - The context is now set old before the run. The arm tests what it says on both trees, and the fixed code's
    path is unchanged (it uses the identity, not the mtime).
- **G9-diff** (`:1213`). The check was "no `split('.')` in the partition block".
  - **Why it changed.** Design 3.6 item 1 says replace the inline load *and the version guard*. Item 2 says the
    Rule A block stays byte for byte. s6a/s6d kept BASE's version guard, so the Rule A block needs no dedent and
    is identical as raw text. The guard is dead code, because the shared loader already refuses < 1.15 (the
    G9-part v1.14 row).
  - **What the check holds now:**
    - no inline loader (`_trse_json.load`, `open(`, `json.load` absent);
    - the shared loader is called, and the next line is `if _trse_ctx is not None:`;
    - any version guard is BASE's exact lines and comes after the loader;
    - the partition Rule A block is byte-identical to BASE **as raw text, no dedent** (stricter than before).
  - **Open point for the owner:** remove the dead guard (Rule A then needs a dedent and is no longer raw
    byte-identical), or keep it as built. I did not change the code here.

## 3. Test gap 8 (DO 2): `FrozenDataset.last_draw` is None under WATCHER's children

**How it works now (read, then run).**
- WATCHER freezes `daily3.json` through the pointer (`agents/watcher_agent.py:896-911`), so its `FrozenDataset`
  has `last_draw` from the manifest. It hands the children the absolute version path (`:914-927`).
- The Step 1 child calls `run_start_dataset_gate` (`window_optimizer.py:2077-2110`), and through it `freeze_for_run`
  (`miner/dataset_authority.py:1274`). The version path is case 2 (`:532-564`), which sets no `first_draw` or
  `last_draw`.
- The s6d loader already re-read the cut-off from `frozen.path` (`trse_context_io.py:100-125`). But it had two gaps:
  - `context_matches` still refused a context with a null `historical_cutoff` whenever the frozen side had one;
  - the re-read used whatever bytes were at the path, not checked against the frozen sha256.

**Code fix (`trse_context_io.py`).**
- `context_matches` (`:161`, `:181`) always compares sha256 and record_count. It compares the cut-off only when
  both sides have it. It never refuses only because one side lacks it.
- `frozen_dataset_identity` (`:100`, `:114`) uses the re-read cut-off only if those bytes hash to `frozen.sha256`.
- File sha256: `0a298083…` → `7106febf5fec9313326e8dc654c192175884e887c602d3ee86dea58103e32ba2`. No other code
  file changed in this pass.

**Test `G8-gap8`** (`g8_watcher_children_frozen`, `:1330`; fixture `make_pub`, `:1290`, a synthetic published tree
with a schema-1 pointer, read by the real `dataset_authority` code):
1. The real `trse_step0.py` builds the contexts on file A (the published version) and on file B.
2. The WATCHER parent runs the real `p05_freeze_dataset` → `pointer`, last draw set. `check_step0_context_identity()`
   gives Fresh on A and `DATASET_SHA_MISMATCH` on B.
3. Children (the bayesian child, and the partition fork child) freeze with the real `run_start_dataset_gate` on
   the path WATCHER handed them. The child code is at `:271` and `:325`, and its signature is checked with
   `inspect.signature`. The test asserts that the freeze is `explicit_version` with **`last_draw` None**.
   - Same-file context: **ACCEPTED**, bounds `[6, 32]` equal to BASE, `Rule A ACTIVE`, no refusal line.
   - Other-file context: **REFUSED**, `[6, 50]`, `context refused (DATASET_SHA_MISMATCH)`.
4. Unit checks on the real `FrozenDataset`:
   - the cut-off is recovered from the frozen bytes;
   - frozen file gone → `last_draw` None → still MATCH on sha256 + count;
   - frozen path holding other bytes with another last draw → those bytes are not used → MATCH;
   - context cut-off null → MATCH;
   - both cut-offs present and different → `CUTOFF_MISMATCH`;
   - count different → refused; sha256 different → `DATASET_SHA_MISMATCH`.

## 4. New tests for the fix-pass behaviour (DO 3)

| Gate | Test | What binds |
|---|---|---|
| L1 | `g_landing_refresh` `:1478` (tree `land_tree` `:1440`: a copy of the code and `miner/`, a synthetic published dataset, a pre-repair context whose four fields equal what Step 0 gives on that data; the real script run in a child with `--root`/`--evidence-dir`) | **good** → exit 0, live = candidate, history 20 entries each = live entry + `carried_from`. **conf +0.01**, **`n_draws` as float (type only)**, **`regime_type` changed** → exit 1, live byte-identical, no history in the tree, stop at the four fields. **failed carry** (lock path is a directory) → exit 1, live byte-identical, four fields had matched. **carry made but wrong** → exit 1, history moved to the evidence folder. **history already there** → precondition stop. |
| F1-dedup | `g_dedup_whole_entry` `:1548` | 6 of 6 carried (shared timestamp, no timestamp, exact twins); second carry 0; a later carry adds exactly the 3 new entries (one shares a carried timestamp) |
| F1-tag | `g_carried_from_tag` `:1583` | own `dataset/source/carried_from/record_kind/context_accepted` kept; tag under `carried_from_1`; no other key added; a non-object is kept as `carried_value` |
| F1-cap | `g_carry_cap_count` `:1606` | full history of newer entries: returns 0, `trimmed 20`, `legacy_trimmed_by_cap 20`, Step 1 entries untouched; older entries: returns 20, `trimmed_existing 20`; return value = carried entries in the file; timestamp order |
| F1-lock | `g_history_lock` `:1651` | 6 processes × 5 appends + 3 concurrent carries, started together: 30 appends and 20 legacy entries, none lost or doubled; lock file at `<history>.lock`; no temp file |
| F1-params | `g_params_exact` `:1682` | 5 matches; 5.9, 5.0, `"5"`, `True` → `PARAMS_MISMATCH`; through WATCHER `run_step`, caller `k_clusters` 5.0 → Step 0 runs |

**Mutants** (runner `mutant_runner_sync.py.txt`, results `sync_mutants_result.txt`): **14/14 caught**, each by its
named gate. After every mutant the file was restored, and its sha256 was checked (`trse_context_io.py: OK`,
`scripts/step0_landing_refresh.py: OK`).
- Gap 8:
  - Ma, no sha256 guard on the re-read;
  - Mb, cut-off compared when the context lacks it;
  - Md, refused when the frozen side lacks it;
  - Me, no re-read.
- Fix-pass units:
  - Mf, no lock;
  - Mg and Mg2, dedup on timestamp, across carries and within one carry;
  - Mh, tags at top level;
  - Mi, `int()` compare;
  - Mj, return value = added.
- Landing script:
  - Mk, no four-field stop;
  - Ml, compare by value only;
  - Mm, no entry-equality check;
  - Mn, carry failure swallowed.

Mg was missed on the first round, because the test's twins all came in one carry. The across-carries arm was then
added, and both Mg and Mg2 are caught.

## 5. Runs (DO 4)

All runs used `~/venvs/torch`, `CUDA_VISIBLE_DEVICES=""`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` under `data/step0_sync/`,
one at a time.

**`tests/test_step0_trse_repair.py`, fixed code: 30/30 PASS, `COMPLETION SENTINEL: PASS`** (`sync_run_fixed_30of30.txt`).

**Same test file on a 5c0e8d2 clone** (`git clone --shared --no-checkout` of the main tree, checkout `5c0e8d2`, at
`/mnt/scratch/tfm_worktrees/sub/s6e_scratch/base_5c0e8d2`, outside the repo; test copy sha256 `da2a5fb9…`):
**3/30** (`sync_run_on_5c0e8d2_3of30.txt`). Every red is for the right reason:

| Gate | Red because |
|---|---|
| G1 | argv still has `--window-size 400 --stride 50 … --trse-context` (F1) |
| G2, G9-step0 | Step 0 writes no `context_identity` |
| G3 | `default_params` still has the three keys |
| G4 | Step 1 write-back rewrote `trse_context.json` (F2) |
| G5, G5-script | a no-identity context with a new mtime is "Fresh" by mtime |
| G6 | no history file after `--force`; 0 of 20 kept (F3) |
| G8-bayes, G8-part | Rule A applied a context of another dataset / with no identity: `[6, 32]` |
| G9-diff | partition path has its own inline loader |
| G10 | `NameError: name 'logger' is not defined` stops Step 1 |
| G8-gap8 | "Step 0 on A wrote no context_identity block" |
| G4-cap, G5-unit, G6-idem, G6-evict, G7, G9-bayes, G9-part, G9-loader, L1, F1-dedup, F1-tag, F1-cap, F1-lock, F1-params | `ModuleNotFoundError: trse_context_io` (the new module) |
| PASS: H0, G8, HYGIENE | harness self-check; the skip path is unchanged behaviour (Beta condition); tree clean |

**The five suites s6a ran** (logs in `data/step0_sync/suites/`):

| Suite | Result |
|---|---|
| `tests/test_watcher_safety_repairs.py` | PASS, 21/21, `COMPLETION SENTINEL: PASS` |
| `tests/test_step1_screen.py` | PASS, mutants 15/15 detected |
| `tests/test_window_anchor_brief2.py` | PASS, mutants 12/12 detected |
| `tests/test_miner_skip_switch.py` | PASS, 32/32 gates, 48/48 mutants killed |
| `tests/test_chapter1_p0_corrections.py` | **FAIL 11/12, only M2** (`re-permit --strategy random`: "mutant still gated random — the mutation did not take"). **Control run by me at 5c0e8d2** on the clone, same data files: the same single M2 red (`test_chapter1_p0_corrections_AT_5c0e8d2.log`). Not from this change. |

**Rule A unchanged** (`sync_rule_a_bytes.txt`; extracted from the file text against `git show 5c0e8d2:`, raw bytes,
no dedent):
- `window_optimizer_bayesian.py`: block `# [S121] TRSE Step 0` … `No context found`, 49 lines, old `:645-693` / now
  `:637-685`, sha256 `0d2850b4…` on both sides, identical.
- `window_optimizer_integration_final.py`: block `_regime_type   = ` … `Rule A SKIPPED`, 21 lines, old `:3015-3035` /
  now `:3017-3037`, sha256 `ca54bafc…` on both sides, identical.
- `git diff -U0 5c0e8d2` hunks for these two files are the same as listed in `READY_STEP0_FIX1` ("Rule A unchanged"),
  and none touches either block. Both files are byte-identical to s6d.

## 6. Landing file list (sha256 now)

Owner-by-hand files (from memory: owner_land): `agents/watcher_agent.py`, `agent_manifests/trse.json`.

| File | Status | sha256 |
|---|---|---|
| `trse_context_io.py` | new; **changed in this pass** (gap 8) | `7106febf5fec9313326e8dc654c192175884e887c602d3ee86dea58103e32ba2` |
| `tests/test_step0_trse_repair.py` | new; **changed in this pass** | `da2a5fb961735526fb2842c540968dc73bba9555f579e1eb6373bc404661e0fc` |
| `scripts/step0_landing_refresh.py` | new; as s6d | `564778bc2911d521532ea537d387eae756eadc71041308314a043a27d3de72a1` |
| `trse_step0.py` | modified; as s6d | `9ecf2acd7c9eedafb2ecb00d36bc2c368b8d4b3730ee2af841bfb6d911ff1307` |
| `window_optimizer.py` | modified; as s6d | `32a372579085d2eb29b3440f031e830896110b1b200cfb85cbd0673ac5b872ec` |
| `window_optimizer_bayesian.py` | modified; as s6d | `c0f5dec9805e417ee3e0abda5cba86edcf0e3ae53983a4b1343a4ebb12423ad6` |
| `window_optimizer_integration_final.py` | modified; as s6d | `37c2b7b4107587fe9eb503d9d859396f067ad11931ca62deb35248b00647aa09` |
| `agents/watcher_agent.py` | modified; as s6d; **owner by hand** | `c5c5229fecdf8716cbc3697c5ef9b780d592c141aa70929ebd3aba366e4cda11` |
| `agent_manifests/trse.json` | modified; as s6d; **owner by hand** | `d668087ad9838f663874b0889fec019fd427bfcfe376051b3accb8efbd948352` |
| `.gitignore` | modified; as s6d | `4b79553e7c95d1d697989b570c66e141c8fe422845a41bba1b732429d9119e7e` |
| `docs/drafts/step0_repair_v1/READY_STEP0_SYNC_20261128.md` | new (this report) | (not self-hashed) |
| `docs/drafts/step0_repair_v1/READY_STEP0_CODE_20261128.md` | as s6d | `64b515c61ea615c71457379833365573d41f9738e1022b94292935d8dddcab9c` |
| `docs/drafts/step0_repair_v1/READY_STEP0_FIX1_20261128.md` | as s6d | `fbb2026c9250652cda117651659d8a5ed35352a2f44c9397f4ab48bce73fd8c1` |
| `docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.md` | as s6d | `e72cbff1d2824481cde835b977ac5cb8b8e0381f6bdb17f23e259a2c4ffcd57e` |
| `docs/drafts/step0_repair_v1/DOC_UPDATES_STEP0_20261128.md` | as s6d | `050a3e3486d042c81367ee9736af16846c66711807fac6fde97493fd54eff315` |
| `docs/drafts/step0_repair_v1/READY_STEP0_TESTS_20261128.md` | as s6b | `5587e4972d953b19c7ad4e60736ea41bfeaa7b1f5522f436be0154ee94d14a83` |
| `docs/drafts/step0_repair_v1/mutants_result.txt` | as s6b | `97a4f53adc4493017ba8b5164c5cbb70495c515350e586319a4f12815b45355c` |
| `docs/drafts/step0_repair_v1/mutant_runner.py.txt` | as s6b | `c34d435e8d76e9f2d46784034d7f1c97e64a2dd6dbf2d907e5103db3b539be87` |
| `docs/drafts/step0_repair_v1/shadow_reference_build_NOT_FOR_LANDING.diff.txt` | as s6b | `110e2524d6060ccbf8dd6da433f9a28c0ef0a79ebb3d877b435a651835e4748c` |
| `docs/drafts/step0_repair_v1/sync_copyin_sha256.txt` | new | `914a26287e40b08906670693f11ff990a92b4b24f2cc7c6fd423ef268a0b6f9f` |
| `docs/drafts/step0_repair_v1/sync_run_fixed_30of30.txt` | new | `1976e61779993a2f9839c9be67d40ada9d484af5c289a3e0de1da74f551a5433` |
| `docs/drafts/step0_repair_v1/sync_run_on_5c0e8d2_3of30.txt` | new | `eb2a2246043b0f0a830c5f90e7b74bf4ce2e14dfc447e46ab288591eaf278139` |
| `docs/drafts/step0_repair_v1/sync_mutants_result.txt` | new | `e4ee1d78585b6e8baad31827dba3f775957011041fa68ab9db4f4f2421153a8d` |
| `docs/drafts/step0_repair_v1/mutant_runner_sync.py.txt` | new | `4105653b8a4bfa747e12ee54f7c1f814239f8796d205b6f9a18e59112940b0e7` |
| `docs/drafts/step0_repair_v1/sync_rule_a_bytes.txt` | new | `f4a6f01f62a9d0ff5ff665229f8828965d30ea825cd649b27075c5531ea52cb8` |

Not landing (`.gitignore:11` `*.log`, so they need `git add -f` if wanted): s6b's
`run_on_5c0e8d2_unpatched.log` (`fc17ad9a…`) and `run_on_shadow_reference.log` (`43f026b5…`). The `.txt` copies above
carry this pass's evidence.

## 7. Open, for the lead

1. **`trse_context_io.py` changed after the s6c attack.** The change is small (cut-off rule plus a sha256 guard),
   and 4 mutants pin it. CLAUDE.md asks for an attack agent that did not write the code before any Beta round. This
   change has not had one.
2. **G9-diff / design 3.6.** Keep BASE's dead version guard (as built; Rule A raw byte-identical) or remove it
   (Rule A dedented). Owner's call. The test passes either way only if Rule A stays raw byte-identical, so removing
   the guard would also need this check changed, by ruling.
3. Gate 22 reds on the untracked `.py` files (`trse_context_io.py`, `scripts/step0_landing_refresh.py`,
   `tests/test_step0_trse_repair.py`) until they are committed.
4. Suite by-products, all gitignored and left in place: `dataset_provenance/` (4 files), `prng_analysis.db` (from
   chapter1), `logs/test_miner_skip_switch/`. Evidence logs are in `data/step0_sync/` (gitignored).
   `find data -name '*.py'` is empty, and `data/` has no symlinks.
5. The scratch outside the repo can be deleted: `/mnt/scratch/tfm_worktrees/sub/s6e_scratch/` (the 5c0e8d2 clone
   and the runner).
6. The suite runs longer than before: L1 runs the real Step 0 seven times and G8-gap8 twice [run time not timed:
   UNVERIFIED].
7. Not changed and still open, as recorded: attack N1 (fork children import the main tree's `trse_context_io`
   after landing), N3, N5. The owner's real landing refresh, by the runbook, is still to be done.
