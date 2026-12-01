# ATTACK · item 4c fix 4 (s12x, 2026-11-30) · target s12w, landing folder `_land_item4c_v4`

**BREAK count: 0.**
- No reachable case was found where an off run differs from base `2eb65de` because an on run came before it.
- No case was found where an on run reads history bytes other than its CLI files.
- No case was found where Step 5 accepts a pair that Step 3 refused.
- **One boundary case, N-1, needs the lead's or owner's call.** It needs a symlink planted by hand in the ramdisk, and no code makes one. With that symlink, a fix-4 on run writes the CLI bytes over the default names and keeps `.ready`. Every later off run then reads the on bytes, with no skip needed. At fix 3 that happened only when the off preload skipped a node. The class is already recorded as theoretical T-1 (s12n). Fix 4 widens it. If the owner treats a hand-planted link as a reachable state, N-1 meets the letter of the BREAK rule.

Notes: 5. Test gaps: 4.

## Prior record

**Searches run.** All were read only, in the main tree `/home/michael/distributed_prng_analysis`. I used `/bin/grep` so that `.json` files are not skipped. Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| # | Command | Hits read |
|---|---|---|
| S1 | `/bin/grep -rlniE "symlink" S`, then each hit filtered for `shm\|ramdisk\|on.only\|step2_on` | One relevant hit: `docs/exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:278` ("ATTACK1 T-1 (cp through a pre-existing symlink at the ramdisk path; no code makes such links)"). The other hits (catalog, Ch. 3/4/12, the gate12 ruling, Phase 3 batching) concern other subjects. |
| S2 | `/bin/grep -rniE "step2_on_history" S \| grep -i link` | none |
| S3 | `/bin/grep -rlniE "X-ITEM4C_R4\|item 4c fix 4\|_land_item4c_v4\|fix4" S` | `X-ITEM4-STEP2_R2_*` and `X-GRADING-LINK_R2_*` hits are other subjects ("fix4" elsewhere). No R4 exists yet. |
| S4 | `ls logs/e2e_session/ \| grep -iE "4c\|fix4"` | `OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt` (read). Fix 4 is covered by advance landing authorization if its attack finds no BREAK, the lead proof passes and Beta has no LIVE objection. New order: attack, then Beta, then proof. |
| S5 | `/bin/grep -niE "4c" docs/TODO_CONSOLIDATED.md` | `:39-42`, `:53` (item 4 row, compare follow-up, item 7) |
| S6 | Read: Beta `docs/exchange/from_beta/X-ITEM4C_R3_BETA_REVIEW.md` (Q1-Q5, Findings 1-2); READY fix 4 (`…/s12w_4cfix4/docs/drafts/item4_v1/READY_ITEM4C_FIX4_20261130.md`); attacks s12t (`ATTACK_ITEM4C_FIX2_20261130.md` B-1 `:64-100`) and s12v (`ATTACK_ITEM4C_FIX3_20261130.md` all); s12n (`…/20261129-225644-s12n_item4cattack/docs/drafts/item4_v1/ATTACK_ITEM4C_20261129.md:43,67,144,148`, T-1) | as cited below |

**Documents that already decide or record the subject**
- Beta R3 finding 2 and Q3 ask for the defect fix 4 answers and for the "on → refresh defaults → off, compare with base" regression.
- Beta R3 Q2: retained on-only dirs; budget for them in both modes.
- s12n T-1 and the R1 request `:278`: `cp` through a pre-existing symlink at the ramdisk path is theoretical, and no code makes such links.
- `X-E2E-GRADE_R1_BETA_REVIEW.md:53` and s12v N-A record the stale off cache, a pre-existing base behaviour.
- s12t N-1..N-5 and s12v N-B are recorded follow-ups (Beta R3 Q4).

**Labels**

| Item | Label |
|---|---|
| Target 1: sequence matrix, 24 cases, all equal to base | ALREADY RECORDED regression (Beta R3 Q3/Q4). Widened here to 3 layouts and more off variants |
| N-1: symlink at the on-only key dir; fix 4 widens it to any off run | ALREADY RECORDED class (s12n T-1; R1 request `:278`). The widening by fix 4 is NEW, measured here |
| N-2: retained on-only dirs, 2 after two on runs | ALREADY RECORDED (Beta R3 Q2; READY §6) |
| N-3: base off reads a stale cache after the defaults change | ALREADY RECORDED (`X-E2E-GRADE_R1:53`; s12v N-A; READY §5) |
| N-4: s12t N-4 (old record after an early-stopped off) unchanged | ALREADY RECORDED (s12t; Beta R3 Q4) |
| N-5: two refresh gates have a vacuous "skip seen" check; under fix 4 the failing preload copy is never reached | NEW (test weakness) |
| Nothing here changes a ruling | — |

**Not searched:** the host outside the repo, the ser8 archives, the private repository, project files outside the repo, and the rigs (no ssh, by rule).

## Setup

- **Landing folder check.** `_land_item4c_v4` holds all 8 files of the fix-3 list plus `FILES.txt`. FILES.txt lists names only, with no hashes. So I checked the sha256 of each file against READY §7: all 8 match (`attack_s12x/target_sha256.txt`).
- **Diff against v3.** `run_step3_full_scoring.sh` differs only in comments plus the two removed blocks:
  - the localhost `rm -f "$RAMDISK_DIR/.ready"` and its exit 3;
  - the remote `ssh … rm -f .ready` and its exclude branch.
  
  The other 4 code files and the 4b/reach tests are `cmp`-equal to v3.
- **Clones** (all under `/home/michael/agent_lanes_20261130/s12x_4cfix4attack/`), each a clone of the main tree at `2eb65de` with files copied in:
  - `tgt`, for the probes;
  - `suite`, for target 6;
  - `v3clone`, holding the v3 files for comparison (its own test file is too old to use; see the probe note on `probe2_v3.py.txt`).
- **Run conditions.**
  - CPU only (`CUDA_VISIBLE_DEVICES=""`), with TMPDIR in the lane.
  - At most 2 python probe/suite processes ran at once. `free -g` showed at least 16 GB available.
  - No ssh: the suite's exec stubs stood in for it.
  - The ramdisk was always a private stand-in (the suite's `tree(real_preload=True)` redirects `RAMDISK_BASE`). `/dev/shm/prng` does not exist after the runs.
- **Probe method.** The probes import the fix-4 suite helpers. These run the real shell, the real `ramdisk_preload.sh`, and the real worker through the `COORD_RETRY` stub, where each remote reads its own cache.
- **Data.** Synthetic draws only (suite fixtures). No draw values were printed; history bytes appear only as hashes or as the labels default/alt/new/old.

## Target 1 · Beta's sequence on every node layout

**Code read**
- On writes under `if [[ "$STEP2_APPLY" == "on" ]]` only:
  - localhost: `run_step3_full_scoring.sh:294-350`, i.e. `mkdir -p "$RAMDISK_DIR"` `:299`, the on-only dir `:312-324`, and the `cp` calls `:325-327`;
  - remote: `:363-385`, i.e. `mkdir -p …/$STEP2_HIST_SUB` `:377` and the `scp` into it `:379`.
- No line writes `.ready` or a default name, and no line removes either.
- The preload (`:99-105`, `ramdisk_preload.sh` unchanged) is the same as at base.

**Sequence (`probe1_refresh_matrix.py.txt`)**
1. Warm every cache (default bytes + `.ready`).
2. A good on run with alt CLI files under the default basenames.
3. Rewrite `train_history.json` and `holdout_history.json` in the run dir with NEW bytes.
4. An off run variant.

Each case ran three times: on fix 4, on base `2eb65de` (the five files from `git show`), and as a fix-4 control with no on run. They are compared on:
- off rc;
- per-node bytes at the off job paths;
- each cache's manifest after off (default names + `.ready`; the on-only dir excluded);
- the off aggregate (`strip_ts`);
- `scoring_jobs.json` (tree path masked);
- worker nodes and retries.

Layouts: L (localhost only), LR (+ stubnode), LRR (+ stubnode, stubnode2).

| Case (off variant) | Layouts | Fix 4 vs base | `.ready` unchanged by on | Skip seen in off stdout |
|---|---|---|---|---|
| no skip | L, LR, LRR | equal | yes | — |
| remote headroom (stubnode at 85%) | LR, LRR | equal | yes | `ABORT: /dev/shm at 85%` |
| local headroom | L, LR, LRR | equal | yes | yes |
| `--dry-run` | L, LR, LRR | equal (jobs file equal) | yes | — |
| `--dry-run` + remote headroom | LR | equal | yes | yes |
| `--dry-run` + local headroom | L, LR | equal | yes | yes |
| WATCHER on both, no failure | L, LR | equal | yes | — |
| WATCHER, off preload scp of **train** fails | LR, LRR | equal | yes | never reached (`Already loaded`, as base) |
| WATCHER, off preload scp of **holdout** fails | LR, LRR | equal | yes | never reached (as base) |
| WATCHER + local headroom | LR | equal | yes | yes |
| WATCHER + remote headroom | LR | equal | yes | yes |
| WATCHER, scp train fails, `--dry-run` | LR | equal | yes | never reached |
| on standalone, then off WATCHER with scp holdout fails | LR | equal | yes | never reached |

**Result: 0 of 24 differ from base** (`probe1_out.txt`, `probe1_results.json.txt`).
- In every case both nodes read one generation: old/old, the stale-but-consistent base behaviour (N-3).
- The no-on control equals the after-on run in all 24 cases. So the on run changes nothing that the off run reads.
- Limit: in LRR, stubnode2 ran no job (the fixture has 2 chunks). Its cache bytes were compared, but its worker was not exercised (test gap 3).

## Target 2 · can an on run still write a default name or the sentinel?

**Code read**
- The on target is `$RAMDISK_DIR/step2_on_history/<train sha>_<holdout sha>/<basename>`:
  - `utils/step2_config.py:717-722` builds the key from two hex-64 values;
  - `:725-750` refuses jobs whose parent and grandparent dirs are not the key dir and `step2_on_history`;
  - `:767-771` refuses two different files that share one basename.
- The shell `cp` (`:326-327`) and `scp` (`:379`) follow symlinks at the destination. Nothing checks for a symlink.

**Probes (`probe2_onwrites.py.txt`, fix 4 vs base; `probe2_out.txt`, `probe2_results.json.txt`)**

| Case | Fix 4 on result | Default names / `.ready` changed by on | Later off vs base |
|---|---|---|---|
| on-only root `step2_on_history` is a regular **file** (mkdir fails), LR | rc 3 "history copy to localhost … failed" | no | equal |
| colliding basenames, different bytes (`a/x.json`, `b/x.json`) | rc 1, generator refuses (`share the basename`) | no | equal |
| colliding basenames, same bytes | rc 0 | no | equal |
| default basenames swapped (train file named `holdout_history.json`) | rc 0 | no | equal |
| train basename `.ready` | rc 0; the copy goes to `<key>/.ready`, not the sentinel | no (sentinel bytes and mtime_ns unchanged) | equal |
| same pair under two basename sets, two on runs, then off with local headroom | rc 0, 0; one key dir holds 4 files | no | equal |
| on with the cwd default files, then refresh, then off with remote headroom | rc 0 | no | equal |
| cold caches, on with local headroom skip | rc 0 (base rc 1) | localhost no; stubnode loaded by the **preload**, same at base | equal |
| cold caches, WATCHER on, off WATCHER with scp holdout failing | rc 0 | written by the **preload**, same at base | equal |
| `step2_on_history` → `.` (symlink), local headroom | rc 0; writes `<cache>/<key>/…` | no | equal |
| **`step2_on_history/<key>` → the cache dir (symlink), local headroom** | rc 0 | **yes: default names now hold alt bytes; `.ready` kept** | **differs**: off reads alt/alt, aggregate differs |
| **same, remote (both caches)** | rc 0 | **yes, both nodes** | **differs** |
| **same, no skip** (`probe2_symlink_noskip_fix4.txt`) | rc 0 | yes | **differs** (off preload `Already loaded`, reads alt) |
| **same, remote, WATCHER on both, no skip** | rc 0 | yes | **differs** |

**The same symlink cases at fix 3** (v3 files, same probe: `probe2_v3.py.txt`, `probe2_symlink_noskip_v3.txt`):
- The on run also writes the default names, and removes `.ready`.
- No skip (standalone and WATCHER): the off preload reloads, and the **off run equals base**.
- With the local headroom skip it **differs** (run in the console, output not saved; same probe, case `symlink_key_local`).
- So fix 4 widens N-1 from "on + a skipped off preload" to "on + any off run".

The rest of target 2 is covered by suite gates, all PASS in `suite_4c_fix4.txt`:
- a job file that names the default dir or another key: `G1.on_layout_refuses_other_dirs`;
- an on copy that fails half way: target 3.

## Target 3 · R1 Finding 3: a failed on copy, then off

| Case (`probe2_out.txt`, `probe_s12v_rerun_out.txt`) | Fix 4 | vs base |
|---|---|---|
| localhost on copy fails half way (on-only holdout read-only), refresh, off with local headroom | on rc 3; default names and `.ready` unchanged | off equal |
| same, WATCHER, off with scp holdout failing | on rc 3; unchanged | equal |
| remote on copy fails (`scp` of `cli/holdout…`), refresh, off with remote headroom | on rc 0, stubnode left out ("history transfer to stubnode failed"); stubnode unchanged | equal |
| same, WATCHER, off with scp train failing | same | equal |
| same, off `--dry-run` | same | equal |
| s12v `kill_local` / `kill_remote` (SIGKILL during the on copy) | rc -9; `.ready` kept (it was gone at fix 3); off with skip reads default/default; next on rc 0 | off aggregate = base (40 rows, 0 differ) |
| s12v `mkdirfail` (remote on-only mkdir fails) | stubnode excluded, on workers localhost only; off reads defaults | — |

- Suite: `G1.partial_local_copy_then_off_gets_defaults` and `G1.remote_history_fail_then_off_gets_defaults` PASS. Each requires `.ready` unchanged and default job bytes.
- **Closed.** On never writes the default names (outside N-1), so a failed on copy leaves exactly the base cache.

## Target 4 · Phase 6 refuses after Phase 5

- **Code** (unchanged from fix 3, by diff):
  - `run_step3_full_scoring.sh:88-92`: the pre-scan removes the record and `.pending` under on;
  - `:641-657`: Phase 5 writes `.pending`;
  - `:702-748`: a Phase 6 refusal removes `.pending` and exits with its rc;
  - `:753-768`: publish after Phase 6.
- **s12v `f2_onfail_p6` re-run on fix 4:**
  - a good on run first;
  - then an on run whose Phase 6 fails: rc 1, `VALIDATION FAILED: Only 14 features found`;
  - no record and no `.pending` are left;
  - **default Step 5 on: rc 1, no model meta.**
- **`f2_kill_after_p5`:** SIGKILL between Phase 5 and the publish leaves no record and a stale `.pending`. Step 5 on: rc 1 ("binding record … is missing"). The next on run gives rc 0 and publishes.
- **Suite:** the `G?.p6*` gates PASS.
- **Step 5 accepting a pair Step 3 refused:** none found.

## Target 5 · s12t B-1 cases re-measured

All four B-1 shapes are in the target 1 matrix and equal base:
- remote headroom;
- local headroom with `--dry-run`;
- local headroom, full run;
- WATCHER with the remote preload scp failing.

Also:
- s12v `twoon_local` / `twoon_remote` (two on runs, then off with a skip): off reads default/default, aggregate equals base.
- s12v `offafter` and `offafter_watcher_ro` (s12v N-A): off rc 0, stdout **equal** to base, aggregate equal. **N-A is gone on fix 4** (at fix 3, `offafter_watcher_ro` gave rc 1 against base rc 0).
- `offonly_full` / `offonly_dry`: rc, stdout, stderr, tree listing, jobs file and ssh/scp call log are all equal to base.

## Target 6 · the 4c suite on the target

- **Run:** own fresh clone `suite` (main `2eb65de` + the 8 files, sha256 checked), CPU only:
  `tests/test_item4c_history_binding.py --baseline-rev 2eb65de --prefix-src …/s12m_item4c --fix1-src _land_item4c_v1 --fix2-src _land_item4c_v2 --fix3-src _land_item4c_v3`
- **Result:** `SUMMARY gates 82/82 red-on-base 58/58 mutants 54/54 in 1472 s`, with no `[FAIL]` line (`suite_4c_fix4.txt`). This **matches READY §4** (82/82, 58/58, 54/54, 1459 s).
- `Z.worktree_unchanged`, `Z.dev_shm_prng_unchanged` and `Z.no_py_under_data` PASS.
- The process exit code was not captured (nohup without `$?`): UNVERIFIED. No FAIL line was printed.
- I ran only this suite: it is the one the brief named. The full list is the lead's proof.

## Notes (not BREAKs)

- **N-1. A symlink at the on-only key dir makes an on run write the default names, and fix 4 keeps `.ready` over them.**
  - Fact: `$RAMDISK_DIR/step2_on_history/<train sha>_<holdout sha>` is a symlink to `$RAMDISK_DIR`, and the CLI basenames are `train_history.json` / `holdout_history.json`. A fix-4 on run then:
    - passes its own checks (rc 0, record published);
    - leaves the CLI bytes under the default names, with `.ready` kept;
    - after that, every off run on that node, skip or not, standalone or WATCHER, reads the on bytes. Its aggregate differs from base.
  - A file-level symlink (`<key>/train_history.json → ../../train_history.json`) works the same way by reading `cp`/`scp` semantics: UNVERIFIED by run.
  - Limits:
    - No code creates such a link. `/bin/grep` over `*.py *.sh` finds `step2_on_history` only in `run_step3_full_scoring.sh` and `utils/step2_config.py`, and no symlink creation under `/dev/shm`.
    - The planter must know both CLI hashes.
    - Anyone who can plant it can already overwrite the default names directly.
    - The class is recorded as s12n T-1. Fix 4 widens its reach (fix 3 needed a skipped off preload).
  - Hit-rate framing: an off arm that reads the on arm's labels would confound the item 7 paired off/on walk-forward against `k/1000`. The direction and size are unknown. The settling measurement is this probe's: the bytes at the off job paths after a serial on → off on a node with the link.
  - Possible shapes, for the lead, as guards (the algorithm is unchanged):
    - (a) before the copy, refuse when `realpath "$STEP2_HIST_DIR"` is not `"$(realpath "$RAMDISK_DIR")/$STEP2_HIST_SUB"` or any component is a link; do the same over ssh;
    - (b) copy into a fresh `mktemp -d` under `step2_on_history`, then `mv` it to the key.
  - Gate missing: test gap 1.
- **N-2. Retained on-only dirs** (Beta R3 Q2; READY §6). Two on runs with different pairs leave 2 key dirs on fix 4 (s12v `twoon_local` listing); fix 3 left 1. A reload or `clear_ramdisk` still wipes them (`ramdisk_preload.sh:114,136,164-166`). Recorded size: about 125 KB per dir (s12v).
- **N-3. Base reads a stale cache after the defaults change.** Fix 4 restores this; it does not fix it. All 24 matrix cases read old/old, as base does (`X-E2E-GRADE_R1:53`; READY §5).
- **N-4. s12t N-4 is unchanged.** A good on run, then an off Step 3 that stops early (rc 1): the record stays, and Step 5 on trains (rc 0) (`f2_older_pair`). s12t N-5 is unchanged: the planted tmp file stays (`f2_kill_after_p5`).
- **N-5. Two refresh gates are weaker than their names.**
  - `G0.refresh_noskip_off_equals_base` and `G0.refresh_watcher_partial_remote_off_equals_base` have `REFRESH_CASES[…][2] = None`. So `skip_seen` is `"" in stdout`, which is always True (`tests/test_item4c_history_binding.py:1057-1063,1102`).
  - Under fix 4 the watcher gate's failing scp is never reached (`Already loaded`, as base). The gate measures "same as base", which is the claim, but it does not exercise a failed reload on fix 4.
  - It is still red on v3 (`F3.` row) and kills its mutants, so it does its job as a regression.

## Test gaps

1. N-1: no gate plants a symlink at `step2_on_history/<key>` or at a file inside it, locally or remotely, and checks the default names after on. (s12n G-3 already lists the T-1 gap.)
2. No gate runs the refresh sequence with the local headroom skip, `--dry-run`, or a WATCHER train-scp failure. Probed here (24 cases), not in the suite.
3. Three-node layout: no gate has a second remote. In this probe stubnode2 had no job, because the fixture has 2 chunks.
4. A cold cache (no warm `.ready`) with on under a local headroom skip, then off: probed here (equal to base), not in the suite.

## Evidence

`docs/drafts/item4_v1/attack_s12x/` (sha256 in `SHA256SUMS.txt`):
- `probe1_refresh_matrix.py.txt`, `probe1_out.txt`, `probe1_results.json.txt` (target 1, 5);
- `probe2_onwrites.py.txt`, `probe2_out.txt`, `probe2_results.json.txt`, `probe2_symlink_noskip_fix4.txt` (target 2, 3; N-1);
- `probe2_v3.py.txt`, `probe2_symlink_noskip_v3.txt` (N-1 on v3);
- `probe_s12v_rerun.py.txt`, `probe_s12v_rerun_out.txt` (s12v probe with base `2eb65de`; targets 3-5);
- `suite_4c_fix4.txt` (target 6);
- `target_sha256.txt`.

Raw trees: `/home/michael/agent_lanes_20261130/s12x_4cfix4attack/` (`p1_full`, `p2`, `p2sym`, `p2symv3`, `pv`, `suite/logs`).

**Hygiene**
- Nothing was committed or pushed. No pipeline, WATCHER, relay, GPU, ssh or network was used.
- Nothing was written to the main tree or to another worktree.
- Nothing was written under `/dev/shm` (it holds no `prng` dir).
- No `.py` files are under `data/`.
