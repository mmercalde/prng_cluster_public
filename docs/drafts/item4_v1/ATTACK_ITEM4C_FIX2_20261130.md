# ATTACK · item 4c fix 2 (s12t, 2026-11-30) · target s12s, landing folder `_land_item4c_v2`

**BREAK count: 1** (B-1: after a good on run, an off run whose preload skips a node reads the on run's history bytes; off output changes against d1dfa3f). Notes: 6. Test gaps: 4.

Under the owner landing rule (`logs/e2e_session/OWNER_RULING_land_auth_4c_outcomeK_20261130.txt:2`), a BREAK from the attack agent means do not land; report to the owner.

## Prior record

**Searches run.** All read only, in the main tree `/home/michael/distributed_prng_analysis`, using `/bin/grep` so `.json` files are not skipped. Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| # | Command | Hits read |
|---|---|---|
| S1 | `/bin/grep -rlniE "check_ramdisk_headroom\|/dev/shm at\|headroom" S` | `PROPOSAL_Unified_Ramdisk_Steps_3_and_5_v1_1.md`, `CHAPTER_4_FULL_SCORING.md:405`, `BACKLOG.md:518`, `LEADS.md:135`, `X-CACHE-POLICY_R2_BETA_REVIEW.md:96`, and older infra proposals. They cover the preload design and memory sizing. None covers on bytes left in the cache and read by a later off run. |
| S2 | `/bin/grep -rlniE "X-ITEM4C\|item 4c" S` | `TODO_CONSOLIDATED.md`, the X-ITEM4C R1 request and review, `LEDGER.md`, `exchange/sync/1-4`, the grading-link R2 pair and the item-6 plan request. |
| S3 | `/bin/grep -rlniE "error row\|'error' key\|sample = data\[0\]\|first row" S` | `X-ITEM4C_R1_BETA_REVIEW.md` finding 2 (an error row in the first position only), and `X-MINER-SKIP-SWITCH-2_R3` (another subject). |
| S4 | `/bin/grep -rniE headroom` over every `tfm_worktrees/sub/*/docs/drafts/item4_v1/*.md` | `READY_ITEM4_FIX2_20261129.md:138-139`: the headroom check is noted as test hygiene, because at ≥80% `G0.preload_redirected` goes red. That note is about a different mechanism. |
| S5 | The earlier 4c attack reports: `s12n …/ATTACK_ITEM4C_20261129.md`, `s12q …/ATTACK_ITEM4C_FIX1_20261130.md`; and the R1 request `X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md`, grep `headroom\|INCOMPLETE\|non-default\|left out` | s12n `:74-80`: a preload failure keeps the record (fix 1's B1). R1 request `:129, :263-265`: remote `.ready` removal is best effort (open note 5). Neither covers B-1. |
| S6 | `ls logs/e2e_session/ \| grep -i 4c` | `OWNER_RULING_item4c_and_offon_20261129.txt`, `OWNER_RULING_item4c_compare_failure_20261130.txt` (strict compare under on is intended), `OWNER_RULING_land_auth_4c_outcomeK_20261130.txt` (the landing conditions) |

**Documents that already decide or record the subject:**
- Beta X-ITEM4C R1, Q2/Q4 and findings 2 and 3 (`docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md:35,39,51,53`). These are what fix 2 answers.
- The READY report (`…/20261130-100421-s12s_4cfix2/docs/drafts/item4_v1/READY_ITEM4C_FIX2_20261130.md`) §2, §3 and §6.
- The owner rulings listed in S6.

**Labels**

| Item | Label |
|---|---|
| B-1 off reads on bytes after a skipped or partial off preload | **NEW**. S1, S4 and S5 hold no record of it. It breaks the off-parity claim that Beta Q4 and the READY report §3 rest on. |
| N-1 publish dies after the rename: rc 1 with a validated record | NEW (READY §6 says "not gated", but only for the case where the pending file cannot be removed) |
| N-2 error row not in the first position passes Phase 6 | ALREADY RECORDED in kind (Beta finding 2 covers the first row only). The other positions are NEW as a measured fact |
| N-3 the step3_result paths are not checked; copied or forged records are accepted | NEW |
| N-4 an older on pair survives a failed off Step 3 | NEW (fix 1's K gates keep the record under off by design) |
| N-5 leftover `.tmp.<pid>` | ALREADY RECORDED in kind (READY §6 "Not gated", SIGKILL class) |
| N-6 off Phase 6 failure parity holds | measured here |
| Nothing here changes a ruling | — |

**Not searched:** the host outside the repo, the ser8 archives, the private repository, project files outside the repo, and the rigs (no ssh, by rule).

## Setup

- Own clone: `/home/michael/agent_lanes_20261130/s12t_4cfix2attack/clone`, made from the main tree at `d1dfa3f`. The 8 files from `_land_item4c_v2/FILES.txt` were copied in. All 8 sha256 values match READY §8. One example: `run_step3_full_scoring.sh` `cf98031d…b5be4`; `utils/step2_config.py` `4ed803d5…ca159`.
- CPU only (`CUDA_VISIBLE_DEVICES=""`), TMPDIR on the big disk, no ssh, nothing written under `/dev/shm`.
- The probe imports the 4c suite's helpers. These are its trees, with the real `run_step3_full_scoring.sh` and the real `ramdisk_preload.sh` with RAMDISK_BASE redirected; `SSH_EXEC_STUB`, `SCP_EXEC_STUB` and the run-stub coordinator, which runs the real worker. On top of that the probe adds two stubs: an ssh `df /dev/shm` stub that answers 85 for one host, and a local `df` stub that answers 85%.
- Each case is run on fix 2 and on the d1dfa3f files (`base_overrides("d1dfa3f")`).
- Probe: `docs/drafts/item4_v1/attack_s12t/probe_4cfix2.py.txt`.
- Data is synthetic only (suite fixtures).

## F3 · .ready and the off cache

**Code read**
- `run_step3_full_scoring.sh:296-303` (localhost): `.ready` is removed first, then the copies; any failure exits 3.
- `:353-361` (remote): `ssh rm -f .ready` runs before the history scp. If it fails, the node goes into STEP2_DOWN.
- `:383` dispatch filter; `:428-430` the pull uses only the good nodes.
- `ramdisk_preload.sh`:
  - `:106`: `check_ramdisk_headroom "$NODE" || continue`. A node at ≥80% is skipped with no reload, on localhost too, and the run goes on.
  - `:114` and `:136`: under `WATCHER_MANAGED_RAMDISK` the dir is not wiped before the copy.
  - `:148-150`: a remote that gets an incomplete copy is non-fatal and stays in the cluster.
- `generate_step3_scoring_jobs.py:240-241`: every node's jobs read `/dev/shm/prng/step3/<basename>`.
- Off dispatch uses the full `distributed_config.json` (`run_step3_full_scoring.sh:404`).

**What fix 2 closes (read and probed):** an on copy that fails part way, local or remote, no longer leaves `.ready`. Removing `.ready` comes first, so an interrupted removal or copy also leaves no `.ready`. The suite gates `G1.partial_local_*`, `G1.remote_*` and `G1.sentinel_not_removable_stops` cover this. The READY log `R_item4c_history_binding.txt` (sha256 `a70b77d6…bf5c556e`, same as READY §5) shows them PASS. By reading, two on runs in a row and read-only dirs fail closed (exit 3, or the preload `return 1` on localhost at `:127-128`).

### B-1 (BREAK) · a good on run leaves its bytes under the default names, and an off run that does not reload a node reads them

The mechanism, by reading:
- A **successful** on run with CLI histories that use the default basenames copies its bytes into the cache, under the default names, and leaves no `.ready` (`:296-303`, `:353-361`).
- Fix 2 relies on the next preload to reload the defaults.
- The preload does not reload a node when:
  - `/dev/shm` is at ≥80% (`ramdisk_preload.sh:106`, localhost or remote); or
  - a remote copy is incomplete in WATCHER-managed mode (`:136` no wipe, `:148-150` non-fatal).
- The off run still dispatches to that node, and its jobs read the on bytes.
- At d1dfa3f the on run never wrote histories to the cache, so the same off run reads the defaults.

The probes start from a warm default cache with `.ready`. A good on run uses alternate CLI histories with the default basenames. Then comes an off run.

| Case | Off preload line | Off job paths give: fix 2 | d1dfa3f | Evidence |
|---|---|---|---|---|
| remote, the node's `/dev/shm` at 85% | `stubnode ❌ ABORT: /dev/shm at 85%` | train **alt**, holdout **alt**; stubnode is in the off dispatch | default, default | `hr_remote.txt` |
| localhost, `/dev/shm` at 85% (off `--dry-run`) | `localhost ❌ ABORT: /dev/shm at 85%` | train **alt**, holdout **alt**, off rc 0 | default, default | `hr_local.txt`, `hrl_*_shell_*.txt` |
| localhost at 85%, **full off run** (real worker, run stub) | same | off rc 0; the off aggregate **differs** from d1dfa3f: same 40 seeds, score differs on 29 of 40, 24 feature keys differ on a sampled seed (`exact_matches`, `residual_*`, `actual_*`, …) | — | `hr_local_full.txt` |
| remote, `WATCHER_MANAGED_RAMDISK=1`, the off preload scp of train to the node fails | `❌ INCOMPLETE: Only 3/4 files copied to stubnode` | train **alt**, holdout default; the node is dispatched | default, default (preload "Already loaded") | `wm_remote.txt` |

- **Why this is a BREAK under the stopping rule:** the off run's behaviour changes. Its features and scores come from history bytes it did not name, with no error. The off-parity invariant (owner ruling 2026-11-29, the off/on comparison) is what Beta Q4 asked to protect.
- **Preconditions:**
  - A prior good on run whose CLI histories use the default basenames. This is Beta finding 3's setup, and the normal shape for a per-origin label file.
  - Then an off run on a node at ≥80% `/dev/shm`, or with a failed remote preload copy in WATCHER mode.
  - How often `/dev/shm` reaches 80% on VM101 or the rigs: UNVERIFIED.
- **Hit-rate framing:** this is plumbing. An off arm that silently reads the on arm's label or train bytes would confound the item 7 paired off/on walk-forward against `k/1000`. The direction and size of the effect are unknown. The measurement that would settle it is a serial on→off run on a node with a skipped preload, checking the bytes at the job paths (done here with stubs) and comparing the off arm's pool hits with a clean off arm.
- **Possible shapes** (for the lead/owner; the current algorithm stays as baseline):
  - (a) Under on, copy the histories to a dir that off never reads. For example, an on-only subdir keyed by the history sha256, with the on job paths pointing there.
  - (b) At the end of an on run, restore the default bytes, or remove the files it replaced.
  - (c) Make the off preload fatal when it skips a node, or leave that node out of off dispatch. This one touches the off path itself.
- **Gate missing:** a good on run, then an off run with a skipped or partial preload, checking the bytes at the off job paths.

### F3 other checks
- **A remote left out still getting work:** no. `:383` keeps only localhost plus the good nodes and drops the down ones; `:430` pulls only from the good nodes. The ssh `rm` failure case is gated (`G1.remote_invalidation_fail_skips_node` PASS in the READY log). Checked by reading.
- **Partial or interrupted copy, two runs in a row, read-only dirs:** fail closed by reading (above). Not re-probed beyond the suite.

## F2 · publish after Phase 6

**Code read**
- `run_step3_full_scoring.sh:84-85`: the pre-scan removes the record and `.pending` under on (not under `--dry-run`).
- `:620-636`: Phase 5 writes the record as `.pending`.
- `:681-682`: the Phase 6 rc is captured.
- `:721-727`: a refusal removes `.pending` and exits with Phase 6's rc.
- `:733-747`: the publish heredoc; on failure it removes `.pending` and exits 1.
- `utils/step2_config.py:659-704`: publish rehashes the scored file against the pending `aggregate_sha256`, writes a temp file, fsyncs, and does `os.replace` (`:689-695`), then unlinks the pending file in a best-effort way (`:700-704`).
- `:822-829`: Step 5 needs `step3_result.status == validated` and `step3_result.aggregate_sha256 ==` the record's.

| Attack | Result |
|---|---|
| Phase 6 fails, under on | No record, `.pending` removed, Step 5 refuses. Gated (`G2.phase6_refusal_publishes_no_record` PASS, READY log). Holds by reading. |
| Kill during the Phase 5 pending write | A partial `.pending` is left. Step 5 never reads it; the next on run removes it (`:85`). No record exists, because the pre-scan removed it. Holds by reading. |
| Kill between Phase 5 and publish | `.pending` is left and there is no record, so Step 5 refuses. By reading; not gated (READY §6). |
| Kill during the temp write, before the rename | `.…step2_binding.json.tmp.<pid>` is left and there is no record. Step 5 refuses. See **N-5** (litter). |
| The scored file changes between Phase 6 and publish | The rehash refuses it (`step2_config.py:667-671`). By reading. |
| **Publish process dies after the rename** (constructed: a PYTHON_LOCAL wrapper runs the real publish heredoc, then exits 1) | Shell **rc 1**, but the record is present with `status validated`. **Step 5 on rc 0, trained, wrote the model meta.** `pubcrash.txt`. See **N-1**. |
| A stale `.pending` later accepted | Only the shell under on calls publish, and the on pre-scan removes `.pending` first (`:84-85`). Not found. |
| step3_result forged, or copied from another run | Accepted, if `status` and `aggregate_sha256` match. See **N-3**. |
| A separately started Step 5 on an older validated pair | An on Step 3 removes the record at its start, so a failed on run leaves none. After an **off** Step 3 that fails before Phase 5, the older on pair stays and Step 5 on accepts it. See **N-4**. |
| **Error row not first** (`COORD_ERRROW` with `_rows[-1]`) | Phase 6 PASSES (it checks only `data[0]`, `:696`). The record is published as validated, and Step 5 on rc 0 trains on 40 rows, one of which has 14 features (the other 39 have 91). `errlast.txt`. See **N-2**. |
| **Off path, Phase 6 failing** (`COORD_ERRROW`, off, fix 2 vs d1dfa3f) | rc 1 / 1. stdout equal, stderr equal, run-dir listing equal. `off_p6.txt`. The off parity of `:681-727` holds. |

## Fix 1 and the port

- **B1:** the pre-scan at `:62-86` is unchanged apart from the added `.pending` line. Gates `G1.preload_missing_source_*`, `G1.preload_readonly_ramdisk_*` and `G1.python_local_fail_*` all PASS, and their mutants are KILLED in the READY log.
- **B2:** compare children get `--step3-binding` (`meta_prediction_optimizer_anti_overfit.py:312-313`, from `:3555`) and `--record-training-input` (`:319-320`). `G2.compare_children_get_step3_binding`, `G2.compare_refused_child_fails_parent` and `G0.compare_off_child_fail_rc_unchanged` PASS in the READY log.
- **Strict compare under on** (owner ruling): unchanged.
- I did not re-run the full suites. Rule: an attack agent runs only what it touched, and I touched no suite. The probe re-ran the real shell 14 times: on, off and both trees.

## Notes (not BREAKs)

- **N-1.** If the publish process dies after `os.replace` (`step2_config.py:695`), the shell still runs the failure branch. That branch (`run_step3_full_scoring.sh:744-746`) removes only `.pending`, so the result is rc 1 with a validated record that Step 5 on accepts. Ways to reach this:
  - a signal;
  - a stdout error in the `print` at `:742`, which is outside the `try`;
  - WATCHER killing Step 3 after publish.

  The bytes Step 5 then trains on did pass Phase 6 and are hash-bound, so no unvalidated data gets in. The issue is that rc and record disagree. A one-line option is to also `rm -f survivors_with_scores.step2_binding.json` in that branch.
- **N-2.** Phase 6 checks only the first row (`:696`). A worker error row in any other position is published as validated and trained on. This is older than fix 2 and the same as at fix 1. Fix 2's claim is "after Phase 6", and that holds. The hit-rate effect is unknown. Two measurements would settle it: count `error` rows in the scored file of each counted on run; or add a gate that refuses any `error` row under on in `check_aggregate`.
- **N-3.** Step 5 does not compare `step3_result.aggregate_file` and `record_file` with the paths it actually reads (`step2_config.py:822-829`). It also accepts a record that was hand-written with `status: validated`. A copied pair is the same validated bytes, so the risk is identity, not content. The record carries no authentication; none is claimed.
- **N-4.** An off Step 3 does not remove the record (`:83`, on only, by fix-1 design). So if an off Step 3 fails before Phase 5 rewrites the scored file, the earlier on pair stays valid for a separately started Step 5 on. This is cross-mode, and the pair is a real earlier validated run. Item 7's frozen run scope (READY §7 b) is the place for it.
- **N-5.** A SIGKILL between the temp write and the rename leaves `.<record>.tmp.<pid>`. Nothing reads it and nothing removes it; the pre-scan at `:84-85` misses that pattern.
- **N-6.** The Phase 5 log line changed from "binding record:" to "binding record pending Phase 6:" (`:636`). There is no caller in the repo outside the shell (`/bin/grep -rln "step2_binding\|sidecar_path_for"` gives only the 4 code files). Not a change in off output, since it prints under on only.

## Test gaps

1. B-1: a good on run, then an off run with a skipped or partial preload (headroom ≥80%, local or remote; WATCHER-managed incomplete remote copy). Check the bytes at the off job paths.
2. The publish process dies after the rename (N-1).
3. A worker error row in a position other than the first (N-2).
4. A real SIGKILL at each of: the pending write, between Phase 5 and publish, between the temp write and the rename (READY §6, TG-1 class).

## Evidence

All files are in `docs/drafts/item4_v1/attack_s12t/`. Lane clone and raw trees: `/home/michael/agent_lanes_20261130/s12t_4cfix2attack/`.

```
ccf898a4938653ee62704ab5ae8abeb3a6b2979cf7dc87095bcf8973f3260d76  probe_4cfix2.py.txt
ffb8e31b9562e7e2fdde37eea8519296cb3f9a9f07a6c3f6be51ac55c470338f  hr_remote.txt
c1d827df285dd7db1c5d12f269b03e475c6ff2cd6e5b2a9910b428df26a94711  hr_local.txt
efcbf7e4545308023827cd1ad8fc6e0cb6472163858bf4ccf78158b8fbef810d  hr_local_full.txt
b20b36c50521f3a201ff9cf2aa91e5e8c7cbe6d793179ca01fcf6542b728751e  wm_remote.txt
e05971eaa8b86b7ad5f66891ccac2dc35c755aaa45af2507db44352d0eb7f2f8  off_p6.txt
f1b18a929e8de312b5ded99b0562b5912d281f79f66912cfa42ac4eef8ffa1c2  pubcrash.txt
f74f51892b030a1ec1aa5c762b3e5b03070fbccba5fa650b052aa147653cdb6f  errlast.txt
9b5341478399a0cef725b297ff91b8b4b57b748e442a09ed6d2b09f05aa22022  hrl_fix2_shell_on.txt
e2874745140c06518f79059ff9c969d05a34d5e3a3370c071851848977563874  hrl_fix2_shell_off.txt
217656a9946c14e9e9c6d83179fb693530c31dca7f1f6c7cc0200cff55cc72f0  hrl_base_shell_on.txt
d5955603a2a815a475284e791d2f802e8f70049e7d9420ee8d134900d3b90161  hrl_base_shell_off.txt
187e307548b5e009e6d984411704638303c88b81eb7439c8c00baf4121c3b1e4  hrr_fix2_shell_on.txt
a1e8ffdf321c7f2f6352a345c6a095fbd1102efc2501c60ede98a2701dd48518  hrr_fix2_shell_off.txt
5e4d825aaa99f32ff73a11d5c277a89f855e28f4f5e7f2fa88a1698491347ee4  hrr_base_shell_on.txt
c526784081eb1443080254f054cc068a3e89dafa1fa4c101063ff8065751203d  hrr_base_shell_off.txt
a47c404ffbbf5c556e70b73ec178bcd669ad45b760259c263195e758ebf276cb  run_hr_log.txt
fa84dc7c7b4774b4127f3acb1d70ce1fcf7a4c19fc88e1fc59f7190d0a05deb8  run_a_log.txt
c56a6f372aca32bfc90a66bc3eff925e402a78f32a4ce7ab6aa33ed1bd2affc5  run_b_log.txt
```

Rerun (torch venv, from the lane clone): `CUDA_VISIBLE_DEVICES="" python3 -B -u probe_4cfix2.py <clone> <outdir> hr_remote hr_local hr_local_full wm_remote off_p6 pubcrash errlast`.

**Hygiene**
- Nothing was committed or pushed. No pipeline, WATCHER, relay, GPU or ssh.
- Nothing was written to the main tree or to another worktree.
- Nothing was written under `/dev/shm`. The probe's caches are under `<lane>/out_*/t/*/_ramdisk` and `stubroot`.
- This worktree has no `data/` dir, so there are no `.py` files under `data/`.
