# X-HASH-POLICY R1 — Team Alpha pre-commit code review request

2026-12-02 PST. The file-hash policy build B1-B7 and B9-B11 as one combined patch (s58h, on top of s53f
V2 and s54f V3), plus the R1 proof-fixup test change (s62f). Round 1.

**Thread check.** No existing thread on this subject: `docs/exchange/LEDGER.md` and
`docs/exchange/to_beta/` have no X-HASH or X-STEP23 entry (checked 2026-12-02; the only "hash" ledger hit
is X-ITEM4C R3's "Hash-keyed on history directory", a different mechanism — item 4c's per-job history
binding). Related threads on other subjects: X-ITEM4-STEP2, X-ITEM4C, X-LL6-BUNDLE (its test is touched by
the R1 fixup), X-BENCHING-SWITCH, X-W2-HOOK, X-W3-BINDING. This thread is new.

Review class: **BEFORE COMMIT**. Step 1 (`window_optimizer.py`), Step 6 (`prediction_generator.py`), Step 5
sidecar, selfplay emit, Chapter 13 diagnostics, ingestion flag, `ml_meta` — the launch path and records for
runs that count (CLAUDE.md "Beta reviews").

Base: main `d6b4235` (`d6b4235afb8c6c5e517feef090001e995c928f65`).

Candidate: landing folder `/home/michael/tfm_worktrees/_land_hash_v1/` (17 files + FILES.txt, list and
sha256 in its FILES.txt). Built 2026-12-02 by s63b: fresh clone at `d6b4235`, then
`STEP23_BATCH_V2_20261202.patch` (sha256 `22523545e49d956eca6f620d401fa083469a7734a7cb07426a55d6dbff7c4a20`),
`WATCHER_HANDDOWN_V2_20261202.patch` (sha256 `17da80f28f9adabbf48698cd59867ebcd536bd89ed3d42d7c4f2d480129d3acc`),
`HASH_POLICY_COMBINED_20261202.patch` (sha256 `3c9dacca69d6602ab88fbf2d468218054943ab76fd66cbfb2c416e92c76eedcf`),
then the fixup patch `PROOF_FIXUP_R1_R2_20261202.patch` (sha256 `19528ea402b601720aef1f16dbdf017e37030a62f7ce10f0c6ad62e10ba3b6ab`,
file `tests/test_ll6_inference_bundle.py` only). Every file is byte-identical to the proven-green state
(`/mnt/scratch/s63b_build/tree`; cmp, 0 differences). **Overlap:** `tests/test_item4_step2_reach.py` and
`tests/test_item4c_history_binding.py` are also touched by the Step 2-3 batch; this folder carries the
**combined** versions (both patches' content), `_land_step23_v2/` carries the STEP23-only versions.
Landing order: step23 first, this folder second (see FILES.txt).

| sha256 | file |
|---|---|
| 82b004b674dcb277b6bfd5a9ab555366b88dd26f9ce5b423049f09e8097dd6b4 | adaptive_meta_optimizer.py |
| 7cbad2a864ac85737a2894ed0f48e24fa25caa80424bc9a37fe7393f2cb85d2c | chapter_13_diagnostics.py |
| 9be36a062fd5ff16366b77d5a51aa5a5ea6f1c8c7436889f4b45c577727904d4 | draw_ingestion_daemon.py |
| 9cfd65d7b8998f7de2382b3ee718d3c53cc97bc99daad1bba3fa0c0d5365d498 | meta_prediction_optimizer_anti_overfit.py |
| f909c7405b6b5cb4c24668471cc19d54574e2dbfcdc92fa86636b31bd6fc7c82 | prediction_generator.py |
| ecdd3bc41ed486d404744f1d9fdd584563b33e7fd28b90a0e6232cf6f8293b51 | selfplay_orchestrator.py |
| 8c6b4a2f740afe1e6e3c8f10d98656f2f9a8980aae620ee7669a10b6ff99003c | tests/test_1b_step6_nn_refusal.py |
| 4c64b52d1510c9b53537472f598f249760218a00e97dc8e15272a9366952a1db | tests/test_ch14_diag_land_defaults.py |
| dbf7271f15658acb9ffbd07ba5856b4fd70ab38cc129fd2ef9b53d145d3b8107 | tests/test_grading_code_gates.py |
| b5653fdb975e69906db325ad0df9bad77fd023a95dba3f0387bf14638d2ed7c9 | tests/test_grading_link.py |
| 47a6ab7a9030266734ea4a6984a218d53e8218eaeb93997db022c67a7208c563 | tests/test_hash_fields_b7_b9_b10_b11.py |
| 864e8f330ab2fea8a456b4ae1a835bf164c05118e17884d90dbe4d2f8cda9867 | tests/test_hash_policy_b1_b6.py |
| 89e53343976a021db6881b628ab189e94709d38b75c2ae4460e9071a305726f3 | tests/test_item4c_history_binding.py |
| 049c91974bf2d3a10dc4720f5790c9e6365bd361a72acf3f0ed1d4cbff58ac5e | tests/test_item4_step2_reach.py |
| e44229ac5d7bbafb0e5762170dc6f6ef43453c902563c1c6f9291f19108a8fad | tests/test_ll6_inference_bundle.py |
| b151bb75a4d3a165321405c92948516b6d06728335f02f2ead590a8864969e45 | tests/test_selfplay_nn.py |
| 9595e2daf2c37b597290b852c5dcb9e0ec9f40a2b44b9e58b477438e9e472273 | window_optimizer.py |

## Owner authority (verbatim, `~/distributed_prng_analysis/logs/e2e_session/`, read only)

- `OWNER_RULING_file_hash_policy_20261202.txt` 07:48: "it should be apolicy as hash's can be traced and fo an
  automated learning code being able to trace files is important". 07:55: "the wording is correct BUT i dont
  want a complete rewrite of the entire code to implment it. task an agent to check". 09:47: "yes, if your
  plan fixes the major issues do it". Also in that file: 10:57 Q1 "yes" (WATCHER runs Step 2 with its hash
  record by default, after the Step 0-6 run), Q2 "yes" (a matching hash may override a newer file date), Q3
  "Fail" (an output that does not match its recorded hash fails the step); 10:59 "yes-- proceed" (the two
  s48h test changes); 11:20 "YES" (Step 6 also refuses a mismatched model checkpoint in intersection mode);
  11:16 "agreed" (one TODO line per open hash item); 11:56 "yes"/"yes"/"yes" (Step 1 fails on changed
  dataset bytes; Step 6 named refusal for a missing recorded model; mark old TODO_MASTER files superseded).
- `OWNER_RULING_step23_faults_first_20261201.txt`: "lets fix the two known step 2-3 faults- first."
- `OWNER_RULING_o6_automatic_20261201.txt`: "yes "WATCHER hands its own rig addresses down to Steps 2 and 3,
  so they always match.""
- `OWNER_RULING_step23_default_follow_20261202.txt`: "# 1 yes."
- `OWNER_RULING_beta_send_if_green_20261202.txt`: "If the proof comes back all green-send the two Beta review
  requests." Scope: s60p fresh-copy proof all green → Alpha may relay to Beta the hash combined patch and
  the Step 2-3 batch V2, with FOR BETA items A-1..A-4, P2-1, P2-2, A-5, A-6. Status: s60p itself was not
  green (R1, R2). The charged fixup chain (s62f build, s62x attack, s62p fresh-copy rerun) is GREEN (below),
  and the lead ordered these requests on that basis. The relay is the lead's call.

## Prior record

**Searches run** (2026-12-02, this worktree at `75dc413`, parent of `d6b4235`). Scope
`SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"`, command
`/bin/grep -rli -E <query> $SC`:

| # | Query | Hits (read) |
|---|---|---|
| S1 | `hash polic\|HASH_POLICY\|Step1DatasetHashMismatch\|split_read_hash\|survivors_sha256` | no hits in the docs scope (the hash track is uncommitted work; s58h READY records the same). The owed TODO line per open hash item is the lead's |
| S2 | `step23\|STEP23\|step 2-3` | `CHAPTER_3_ALIGNMENT_AUDIT.md:1147` and X-0001 request `:27` (old Brief-I closure report — another subject); `PROPOSAL_STRATEGY_ADVISOR_LIFECYCLE_INTEGRATION_v1_0.md:124` (another subject); `docs/TODO_CONSOLIDATED.md:60` (Step 0-6 blockers B16, O-6) |
| S3 | `LEDGER.md`, `to_beta/` listing | no X-HASH / X-STEP23 thread (see header) |
| S4 | `grep -n -i hash docs/TODO_CONSOLIDATED.md` | `:43` item 4c history hashing (LANDED), `:46` grading link W2 sha256 binding (LANDED), `:51` C4 second reads in Step 6 (OPEN), `:58` item 6 N1 "path settings as hashes" (RECORDED). The hash-policy B-items have no TODO row yet (owed by the lead) |
| S5 | owner rulings `logs/e2e_session/` | the five ruling files named above, read in full |

Also read in full this session: `docs/exchange/RELAY_PROTOCOL.md`, `AGENTS.md` §5,
`X-ITEM4C_R3_ALPHA_REVIEW_REQUEST_code.md` (as the form model); s58h `READY_HASH_POLICY_COMBINED_20261202.md`;
s60x `ATTACK_LAST_FIXUPS_20261202.md` and its `evidence_s60x/part2/PART2_FINDINGS.md`; s60p
`PROOF_STEP23_AND_HASH_20261202.md`; s62f `READY_PROOF_FIXUP_R1_R2_20261202.md`; s62x
`ATTACK_FIXUP_R1_R2_20261202.md`; s62p `PROOF_FIXUP_RERUN_20261202.md`; s57f
`READY_STEP23_BATCH_V2_20261202.md` (for the overlap and the shared proof). Anchors re-checked in the
candidate tree: `window_optimizer.py:732-779,966,1270-1302,1358`; `prediction_generator.py:1051,1099-1158,1649`;
`selfplay_orchestrator.py:1461-1489`; `tests/test_ll6_inference_bundle.py:267-303,588-613`.

**Labels.**

| Item | Label |
|---|---|
| The B1-B7, B9-B11 designs and the s53f/s54f fixes | ALREADY RECORDED (owner rulings 2026-12-02 07:48-11:56; s53f/s54f READYs; s49x/s50x/s52x/s56y attacks). NEW as code |
| s60x P2-1, P2-2, P2-3..P2-8 | ALREADY RECORDED as findings (s60x Part 2). Carried here as questions |
| R1 fixup (ll6 checked set-aside + presence check) | ALREADY RECORDED as owed (s60p §4 R1); the change itself is NEW (a Beta-reviewed test) |
| s62x A1-A4 | ALREADY RECORDED (s62x attack). Carried here as a question |
| Open items from s49x/s50x/s52x/s56y | ALREADY RECORDED in those reports (status, see Q15) |
| Proof and rerun results | NEW (measurements) |
| Anything that changes a ruling | None |

**Not searched:** the host beyond the ruling files and this box's scratch trees; ser8 archives; the private
repository; rigs and Proxmox hosts; project files not in the repository; live run state. The hash records
live in s58h's worktree (`/mnt/scratch/tfm_worktrees/sub/20261202-131235-s58h_hashcombine/`), read there.

## What changed and why (plain words)

The owner made file hashes a policy on 2026-12-02: an automated learning code must be able to trace the
files each step reads and writes, by hash, never by name, size or date — and without a rewrite of the code.
This patch builds the six gaps on the Step 0-6 path (survey B1-B6) plus the B7/B9/B10/B11 record fields,
one step at a time:

- **B1/B2/B3, Step 1.** The run records the sha256 of the history files it writes, and of the dataset it
  reads. A frozen run whose dataset bytes changed now refuses **before the window search is dispatched** —
  no search, no coverage record, no chunk link, no config, no history. The split, the record and the TRSE
  identity all come from the one set of checked bytes (no second read). Why: s56y F1/F2 measured the old
  check refused after the search, and (e) that the TRSE identity re-read the file.
- **B4/B5/B6, Steps 5-6.** The Step 5 sidecar names the lottery data file and its sha256. Step 6 refuses a
  model checkpoint whose sha does not match the Step 5 identity, in every mode, with a named refusal (not a
  traceback) when the recorded model is missing; a refusing run retires the earlier canonical file. Step 6
  records every input file it reads with its hash, and the sealed scored record carries
  `w2_input.checkpoint_sha256`. Why: s50x W8 (B5 checked only when Step 5 ran with a binding id) and the
  owner's 11:20 "YES".
- **B7/B9/B10/B11, records.** `ml_meta` results, selfplay candidates, Chapter 13 diagnostics and the
  ingestion flag each record the sha256 of what they read or wrote. The selfplay emit check opens with
  `O_NONBLOCK` and hashes only a regular file: a FIFO, `/dev/zero`, a directory or process substitution
  records `null` at once and never blocks. Why: s56y G1 measured the emit hung on a FIFO.
- **R1 fixup.** `tests/test_ll6_inference_bundle.py` gets the same checked set-aside the other Step 6
  comparison suites have (drop only exactly the four expected B6 roles, then compare), plus a presence
  check. Why: s60p charged R1 — the suite compares the Step 6 CLI default output with a base run and did
  not know the B6 `agent_metadata.inputs` entries.

Not in this patch, by instruction: B8 (the Step 2-3 binding under WATCHER; owner plan 09:47, after the
Step 0-6 run), the C4 checkpoint second read (`TODO_CONSOLIDATED.md:51`), `agents/watcher_agent.py` and
`agent_manifests/`. No file is in the owner-by-hand set.

What changes for a run whose files do not change and whose model matches its sidecar: nothing, except the
new recorded fields. Measured by B1/B2/B3, G19, `s1_defaults` and DEF-KEYS. These are plumbing changes;
nothing here measures TFM's hit rate.

## Evidence

**s58h build, 12 suites green, each in its own clone** (worktree
`/mnt/scratch/tfm_worktrees/sub/20261202-131235-s58h_hashcombine`; runners and lane summaries in
`docs/drafts/hash_policy_v1/evidence_s58h/`):

| Suite | Result |
|---|---|
| `test_hash_policy_b1_b6.py --jobs 6` (new) | run 2: 11/11 gates, 38/38 mutants red |
| `test_hash_fields_b7_b9_b10_b11.py --out` (new) | 7/7 gates, 39/39 killed |
| `test_grading_link.py` | 62 passed |
| `test_grading_code_gates.py --out` | 13/13 gates, 13/13 killed |
| `test_selfplay_nn.py all --parallel 4` | run 2: 46/46 gates, 59/59 killed |
| `test_1b_step6_nn_refusal.py` | 8/8 gates, 9/9 killed |
| `test_e2e_vote_harness.py` | 15/15 gates, 17/17 killed |
| `test_chapter1_p0_corrections.py` | 12/12 |
| `test_step0_trse_repair.py` | 44/44 |
| `test_step0_switches_item6c.py` | 16/16 |
| `test_flag_model_binding.py` | 60 passed |
| `test_step5_old_vmap_guard.py` | 33 passed |

Run-1 fixes, no product change: MZ4 gets a static parse-count check (ENC); G-STEP6-SAME in
`test_selfplay_nn.py` checks and sets aside the four B6 entries (s58h §3).

**Earlier attacks:** s49x, s50x, s52x on the V1/V2 forms; s56y on V2+V3 — findings closed by s51f, s53f,
s54f and this build (s58h "Open items" table). s60x Part 2 on this combined §1: **no finding on the Step 1
precheck**; P2-1 WEAK (tests): mutant MP1 survives B2/W2/W2R — "frozen and unreadable raises before
dispatch" (`window_optimizer.py:766-768`) has no gate. P2-2 WEAK (tests): mutant MQ4 survives every
B9_SOURCE_KINDS case — no case has a FIFO with a live writer (`selfplay_orchestrator.py:1480`). P2-3..P2-8:
notes (emit probe releases a blocked writer; realpath at record time vs hash at read time; precheck fails
open on a different path spelling or failed import; FIFO swapped for the frozen file blocks the precheck;
an os.stat-by-path mutant is equivalent outside a race). Evidence: `evidence_s60x/part2/`.

**s60p fresh-copy proof** (worktree `/mnt/scratch/tfm_worktrees/sub/20261202-141227-s60p_freshproof`, logs
`/mnt/scratch/s60p_proof/logs/A_<suite>.log`, sha256 in `evidence_s60p/LOG_SHA256SUMS.txt`). Green on A:
`test_hash_policy_b1_b6.py` 11/11 + 38/38 (`f096968d38a963e0`); `test_hash_fields_b7_b9_b10_b11.py` 7/7 +
39/39 (`9cf2349735e0389d`); `test_grading_link.py` 62 and `--mutants` 85/85 (`093861a91218d144`);
`test_grading_code_gates.py` 13/13 + 13/13 (`19530e6ef65dfd58`); `test_selfplay_nn.py` 46/46 + 59
(2002 s); `test_1b_step6_nn_refusal.py` 8/8 + 9/9 (`a4aee098918b2e74`); `test_e2e_vote_harness.py` 15/15 +
17/17 (`3f203c08ba3a447b`); ch14 single 87/87 + 9/9, compare 30/30 + 2/2; walk-forward 108/108. **R1:**
`test_ll6_inference_bundle.py` red on A, 13/14 gates (`A_ll6_inference_bundle.log` `391e84f72993fdda`; the
B6 `agent_metadata.inputs` entries not set aside), green on B (14/14, 13/13). NOT GREEN overall.

**Pre-existing reds (status, not findings):** P1 `test_s172_miner_seed_start.py` G-E2E red at load ~115,
passes at load ~19. P2 dataset-authority suites red in a fresh clone without the git-ignored `daily3*.json`
files; green with them (A and B) — these runs answer s58h's owed question: the Step 1 precheck changes
nothing for those suites. P3 `test_registry_ll_register.py::test_ll_argv_behaviour` red on clean
`d6b4235` (was green at `883f39d`). P4 root `test_prediction_generator.py` 12 failures, recorded
`TODO_CONSOLIDATED.md:48`. P5 `test_loop_entry_replay.py` 10/12 (E09, E28 `NOT_BUILT`; M_E43G_JOURNAL
survives). P6 `test_pwc_backup_stage3.py` 9/14 gates, 12/28 mutants, stale anchors. All six are red on
clean `d6b4235` too.

**s62f fixup (R1), tests only, green:** patched `test_ll6_inference_bundle.py` 14/14 gates, 13/13 mutants
killed, rc 0 (`logs/s62f_ll6_patched2.log` `117c5eb8…53998c`; the four mutants that lost credit in s60p
kill again); clean-tree inert run 14/14 + 13/13 (`155b2b44…472d6f`).

**s62x attack on the fixup: no BREAK.** A1-A4 WEAK on the ll6 set-aside (a wrong hash value, a wrong
`file`, a checkpoint hash taken from the wrong file, and B6 removed together with all six markers all pass
gate G2) — each is caught by the B6 gate (`tests/test_hash_policy_b1_b6.py:778,786,787`, all red in the
cross-check). A6 OK with a note: the 13 mutants still mean what they did; `step6_flag_not_set` goes red via
the existing [1b] refusal, the presence check being a redundant second reason. Controls M5-M9, R2d-R2g
fail as designed. Logs table in the report (`s62x_ll6_*.log`, `s62x_b6_*.log`).

**s62p fresh-copy rerun: GREEN** (logs `/mnt/scratch/s62p_proof/logs/`). A = `d6b4235` + 3 patches +
fixup, B = clean. `test_ll6_inference_bundle.py` A 14/14 + 13/13 (`feb2b778…8897d`, detail carries
`hash_policy_inputs_present: True`) / B 14/14 + 13/13 (`16b8e3b7…23f2ae`);
`test_why_report_flags.py` A 32 / B 32; `why_flags_mutants.py` 25/25 both, logs byte-identical
(`cffd934e…4b60`).

**UNVERIFIED without the fleet:** a real WATCHER Step 1 run through the precheck; real B9 emit behavior on
rig-scale files. Everything above ran CPU-only with `CUDA_VISIBLE_DEVICES=""`.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS
EVIDENCE`. Yardstick: these are plumbing gates; nothing here measures TFM's hit rate against `k/1000`.

- **Q1 (FOR BETA 1).** G17 (`tests/test_grading_link.py`): the test checks `input_sha256.lottery_history`
  equals the sha of the history bytes, then sets `input_sha256` aside before the legacy comparison (owner
  yes 10:59). Any objection?
- **Q2 (FOR BETA 2).** S5 (`tests/test_grading_code_gates.py`, `s5_ch13_legacy`): the same check and
  set-aside, and the drop from a baseline that already carries B10. Any objection?
- **Q3 (FOR BETA 3).** G19 and `s1_defaults`: `drop_hash_policy_inputs` sets aside the appended Step 6
  entries only when they are exactly the expected roles, in order and count, each `{file, hash, required,
  role}` with a `sha256:`+64-hex hash; anything else stays and fails. The right form, or should the
  comparison be narrowed instead?
- **Q4 (FOR BETA 4).** G61 pops `data_context.lottery_data` (B4) before the sidecar comparison; the same
  one-line set-aside sits in `test_ch14_diag_land_defaults.py`, `test_item4_step2_reach.py` and
  `test_item4c_history_binding.py`. Any objection?
- **Q5 (FOR BETA 5).** DEF-KEYS (`tests/test_selfplay_nn.py`, `gate_default`): checks `survivors_sha256`
  equals the sha of `survivors.json` in the candidate and every policy_history file, then discards that key
  before the `33f21ea` comparison (owner yes 10:59). Any objection?
- **Q6 (FOR BETA 6).** G-STEP6-SAME (new in s58h): checks and sets aside the four appended Step 6 entries
  before the pool/score comparison. Is a checked set-aside the right form here, or should the gate compare
  only `predictions` and scores?
- **Q7 (FOR BETA 7).** The `test_1b_step6_nn_refusal.py` M7 anchor now starts with `\n` so it matches the
  [1b] retire call only, not the B5 one. Any objection?
- **Q8 (FOR BETA 8).** The sealed Step 6 record adds `w2_input.checkpoint_sha256` in scored mode
  (`prediction_generator.py:1649`). No reader consumes it yet (s50x §5). Acceptable to add the field
  before its reader?
- **Q9 (carried, s53f FOR BETA 1).** B5/W3 refusals exit 1, the same as W2's; [1b] uses its own code 4.
  Is 1 the right code for WATCHER's escalation?
- **Q10 (carried, s53f FOR BETA 2).** W3 also retires the earlier canonical file (moves it to
  `predictions/history/retired_after_refusal_*`) when the checkpoint is missing or foreign. Acceptable?
- **Q11 (carried).** Step 1's dataset check now refuses before the coordinator exists, while the freeze's
  run-provenance record is already written. The right place?
- **Q12 (carried, s54f §6, s56y G2).** B9 records `null` for a correct read through process substitution
  (the task's rule: hash only a regular file). Acceptable, or must it record the read sha with the path
  actually read?
- **Q13 (s60x P2-1).** No gate for "frozen and unreadable raises before dispatch"
  (`window_optimizer.py:766-768`); mutant MP1 survives B2/W2/W2R. Carry it, or add the gate before commit?
- **Q14 (s60x P2-2).** No B9_SOURCE_KINDS case has a FIFO with a live writer; mutant MQ4 (hashes FIFOs and
  sockets) survives. Carry it, or add the case before commit?
- **Q15 (open items, recorded).** May these stay open as recorded follow-ups: s50x W1/C4 (B5 hashes a
  second read of the checkpoint; the factory re-reads the sidecar; Step 6 re-reads the scored file —
  `TODO_CONSOLIDATED.md:51`); s50x W3 (missing checkpoint without `step5_identity`: traceback or
  mean-fallback, `CHAPTER_7_AUDIT.md:200-212`); s50x W8 (B5 checks only when Step 5 ran with a binding id);
  s50x §5 (no reader for the new fields); s49x A3/A4 (Chapter 13 acceptance and
  `synthetic_draw_injector.py`); s52x V7 (loaders keep `raw`, peak memory); s56y (d) (concurrent Step 6
  runs in one cwd can retire a fresh file; WATCHER is sequential)?
- **Q16 (R1 test change, s62x A1-A4).** The ll6 gate now requires the B6 entries to be present with exactly
  the expected roles when the code under test carries the B6 appending, then drops only those entries
  (`tests/test_ll6_inference_bundle.py:588-613`). s62x A1-A4: wrong hash values, wrong `file` values and a
  marker-plus-code removal pass G2, and each is caught by the B6 gate instead. Acceptable for this commit?
- **Q17 (open).** Anything else that should stop this patch from landing on `d6b4235`, given the owner's
  rulings (policy without a rewrite; the 10:57-11:56 answers), the s60x/s62x attacks without a BREAK, the
  s62p GREEN rerun, and the pre-existing reds P1-P6 stated above?
