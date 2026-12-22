# X-B123-SETTINGS R5: Alpha review request. CODE review before commit (row B166, d4: one live Step 1 run per checkpoint folder)

## Prior record

**Thread.** This thread is X-B123-SETTINGS. Rounds so far (`docs/exchange/LEDGER.md`):
- R1: `to_beta/X-B123-SETTINGS_R1_ALPHA_REVIEW_REQUEST_step1_published_trial_settings.md`, your review `from_beta/X-B123-SETTINGS_R1_BETA_REVIEW.md` (`LEDGER.md:139`, REVIEW RECEIVED).
- R2: `to_beta/X-B123-SETTINGS_R2_ALPHA_REPLY_...`, your review `from_beta/X-B123-SETTINGS_R2_BETA_REVIEW.md` (`LEDGER.md:144` UNAVAILABLE, `:146` REVIEW RECEIVED).
- R3: `to_beta/X-B123-SETTINGS_R3_ALPHA_REVIEW_REQUEST_...`, your review `from_beta/X-B123-SETTINGS_R3_BETA_REVIEW.md` (`LEDGER.md:152`: NEEDS EVIDENCE on Q1-Q4, because the request listed no searches).
- R4: `to_beta/X-B123-SETTINGS_R4_ALPHA_REPLY_...` (`LEDGER.md:153`, `:154`: UNAVAILABLE twice; no review). The owner allowed R4 as "one-time exception" (RF:1594).
- So R5 is the next free round number: the highest round in `LEDGER.md` and in `to_beta/` and `from_beta/` is R4.
- `DEFERRED.md:43`, `:44`, `:54` hold your R1 Q6, R1 Q9 and R2 Q4 (THEORETICAL).

Rounds 1 to 4 reviewed d3 (which trial's settings Step 1 publishes). d3 landed; row B123 is closed (`docs/TODO_CONSOLIDATED.md:11`). This round is d4, the follow-on row B166, which the owner put on this thread (RF:1309, RF:2625).

**Which earlier points of this thread d4 answers.**
- **F2 of d3** (R3 request Q2 and Q3, repeated in R4): "where the clashing run's record is not visible to the writer ... closed only by the per-checkpoint-folder lock, d4" (`to_beta/X-B123-SETTINGS_R4_ALPHA_REPLY_...:128-129`). You never answered it in substance: R3 was NEEDS EVIDENCE on the prior record, and R4 was UNAVAILABLE. d4 is that lock. Q6 below asks it.
- **The measured two-resumers status on row B166** (`TODO:416`): rows `(2, 200)` and `(2, 201)` overwritten on main. The three `..._until_d4` probes that pinned it are flipped to "refused".
- **Gemini X-B123-D3 R1 finding 5** (`from_gemini/X-B123-D3_R1_GEMINI_REVIEW.md:149-151`): the shared `<ordinal>.tmp` name in `write_row_run_binding`. Owner 2026-12-15 09:38 put it into d4 (row B166 text).
- **Not answered by d4:** your R2 Q4 (L-B, `DEFERRED.md:54`). It is a serial resume after a lost flush, not two live processes. The R2 hand route is not answered either: "R2: not closed by d4 (the lock stops only live processes ...)" (RF:1444). Your R1 Q6 and Q9 are not answered.

**The rulings.** RF = `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored, on the lead's machine). `RULINGS_d4.txt` in the records folder holds the lead's copy of the lines cited (`RF:<line>`).

| Ruling | What it says | Where it bears |
|---|---|---|
| RF:946 | "a per-checkpoint-folder lock becomes its own row, given to a free agent now" | the row |
| RF:1227 | "F2: stated limit until the d4 lock; d4 follows d3." | Q6 |
| RF:1299-1310 (2026-12-14 13:58) | the eight d4 answers; "7. Beta before landing, inside X-B123-SETTINGS"; "8. ... the P2 flip by name: refused, no retry, never ..." | Q1-Q6 |
| RF:1348-1349, RF:1444 | "the d4 lock only stops two live processes" | Not asked |
| RF:2405 (2026-12-19) | "P1: option B, judged by outcome. After a lost lock, none of the three files (the study database, prng_analysis.db, optimal_window_config.json) is written ... The D6.2 rule change is stated in READY word for word and goes to Beta with d4." | Q3, Q4 |
| RF:2479 | "d4: option (b). I allow a third round, and it is the last: one build, one attack, then Beta." | the OFD lock |
| RF:2614, RF:2623 | the attack's points as one batch; "d4: all seven accepted as you recommend, as stated limits or test additions" plus the launch test | Limits L1-L5; Q2 |
| RF:2625 | "Refit: yes ... No design change ... then Beta on thread X-B123-SETTINGS" | this request |
| RF:2756, RF:2782 | "d4 refit: leave the lock take where it is. Record it as a stated limit, and add it to the U-34 activation list"; the timed `n_parallel 2` run "is not run today" | Limit U |

Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/exchange/`, on main `1cf593d`, run by Alpha agent s540a on 2026-12-22: `/bin/grep -c -i -E "<term>"` per list file, `/bin/grep -l -i -E` over the rest, `grep -r -l -i -E` over `docs/exchange/`. Every hit below was read.

**Search 1: the item's own words.**

| Term | Hits | What the hits are |
|---|---|---|
| `B166` | TODO 5 lines; exchange 2 files (case-insensitive) | `TODO:416` (the row); `:11` (row created with B160); `:373`, `:410`, `:422` name it. The two exchange hits are a sha256 that contains `b166` (X-PWC-STAGE4 R2 notes), not the row. |
| `B123 d4\|B123-D4\|d4\b` | catalog 2, TODO 14, BACKLOG 1; governing docs 41 files; exchange 21 | In the governing docs every `d4` hit is a "D4" label of another audit or chapter (read: CHAPTER_4/6/7/10/11/14 and their audits). The real hits are the TODO rows and the X-B123-SETTINGS and X-B123-D3 files. |
| `X-B123-SETTINGS` | TODO 4; exchange 12 | The R1-R4 files above and the ledger. |
| `s424a\|s428a\|s434a\|s540a` | none | The build, attack and refit records exist only as drafts. |

**Search 2: the mechanisms.**

| Term | Hits | What the hits are |
|---|---|---|
| `checkpoint\.lock\|checkpoint[- ]folder lock\|per-checkpoint-folder lock\|checkpoint lock` | TODO 3; exchange 3 | `TODO:410` (B160: "the checkpoint-folder lock that round 6 added was taken out again in pass 8 ... d4 (row B166) decides the lock"); `TODO:422` (B169: the d4 U-34 limit, "to settle before switch-on", owner 4:35 PM, 4:41 PM); `:11`; X-B123-D3 R1 Gemini request; X-B123-SETTINGS R3, R4. |
| `F_OFD\|OFD lock\|open[- ]file[- ]description` | none | The lock kind is recorded only in the drafts. |
| `fork` | catalog 2, TODO 1; governing 4 files; exchange 7 | `PROPOSAL_S172_RANGE_MINER_v1_4_5.md` (assembly uses spawn or forkserver, not fork; matches the launch inventory). CHAPTER_2 and catalog: "import, never fork" (copying code). Exchange: Gemini X-B123-D3 R1 (`:32`, the `n_parallel > 1` fork), and five other threads on other subjects. |
| `two (Step 1 )?process\|concurrent resume\|second process\|two resumers` | TODO 2; exchange 6 | `TODO:416`; Gemini X-B123-D3 R1 findings 3 and 5; X-B123-SETTINGS R3, R4; X-SELFPLAY-ENGINE and X-OUTCOME-K125 (other subjects). |
| `local filesystem\|not on a local\|NFS` | TODO 1; governing 7 files | `TODO:416` (the refusal, "no override"). The chapter hits are old NFS notes on other scripts (CHAPTER_3, 4, 9, 12). |
| `resume` | read as part of the rows above | `TODO:416` and R2 Q4 (`DEFERRED.md:54`); no other ruling on concurrent resume. |

**Not searched:** the host, ser8 archives, the private repository, project files outside the repository, `logs/` beyond the lead's cut in `RULINGS_d4.txt`, and Alpha's earlier drafts ATTACK_s411a, ATTACK_s418a, READY_s414a (summarised in `READY_s434a.md`).

| Item | Label |
|---|---|
| The lock (OFD, per checkpoint folder), its take sites, refusals and self-check | ALREADY RECORDED: row B166 (`TODO:416`); RF:1299-1310, RF:2479 |
| The D6.2 exception and the checks before every write after a loss | ALREADY RECORDED: RF:2405 |
| The launch test (35 real launch calls) | ALREADY RECORDED: ordered at RF:2623 |
| Limits L1-L5 | ALREADY RECORDED: ruled stated limits (RF:2623) |
| Limit U (the take runs before U-34's refusal) | ALREADY RECORDED: RF:2756, RF:2782; row B169 (`TODO:422`) |
| The per-process temp name in `write_row_run_binding` | ALREADY RECORDED: Gemini finding 5; row B166 |
| R5 on a thread that has used four rounds | CHANGES A RULING? The relay protocol allows three rounds per thread (`RELAY_PROTOCOL.md:53`); R4 was a one-time exception (RF:1594). The owner sent d4 to this thread (RF:1309, RF:2625). Whether that covers R5 is the owner's call. |

## Where to read it

- **Review clone:** `/home/michael/tfm_worktrees/d4-beta-r5-20261222`. Its HEAD is `64f424205e899633abe820dcb9058bc385a5f14a`, current main. The whole package is applied and not committed, no remote. The package was checked and measured on `1cf593d` (READY_s540a); main has since gained three exchange commits and the B143+B144 landing (`019c162`), and none of them changes a file of this package (checked by the lead with `git diff --name-only`); `git apply` on `64f4242` was clean. The suites were not run again on `64f4242`.
- **Round 5 on this thread:** the relay protocol allows three rounds per thread (`docs/exchange/RELAY_PROTOCOL.md`, section 2 item 5). The owner approved round 5 on 2026-12-22 1:14 PM as a one-time exception for d4 (RF:4482), because he sent d4 to this thread (RF:1309, RF:2625). Round 4 was a one-time exception too (RF:1594).
- **Package:** `package_s540a.diff`, 6393 lines, 26 paths, sha256 `2239b23adbbcd285654744414a3f630c51d3c411d1a46a96c94fa9b809c6b2a2`. It is byte for byte the refit package `package_s434a.diff`, made on `f7546c4`. It applies on `1cf593d` with no offset. Since `f7546c4` no commit touched any of its 26 paths.
- **Records:** `docs/drafts/d4_beta_request_20261222/` (this request, `READY_s540a.md`, `package_s540a.diff`, `evidence_s540a/`, `SHA256SUMS`). The build record is `READY_s434a.md` (sha256 `26d1feec831de23e4d68f44e44bd6d20edc30f613d3f9619061a4bb721cbca32`) with `evidence_s434a/` (sums in `SHA256SUMS_s434a`, sha256 `f694c20888df76202505eec49f46ede170deac27801c61cb8221ca485fe06135`), and `RULINGS_d4.txt` (sha256 `73d995e8367b553601bf091aed2ba672733970533b7a814acbaffb25d2d43916`). The lead places them in the clone under `docs/drafts/d4_refit_20261219/`.

| File in the clone | Status | Lines | sha256 |
|---|---|---|---|
| `utils/checkpoint_folder_lock.py` | A | 663 | `df187f9c87f80e6002412c0b2144b73f0a739e8fb630442aca2830ecd9d42a4c` |
| `window_optimizer.py` | M | 2837 | `e591d3e6dd2281d773f01634d4c4ceb14f588e6903971aee660a1d6b968c9c8d` |
| `window_optimizer_bayesian.py` | M | 3019 | `a82bdc994f42894435975aec81d06a7d7fceca5ee2adafe741f9c3bb31487c15` |
| `window_optimizer_integration_final.py` | M | 4881 | `696c258284219813908cf2f66e381b12899d6fe53da9fa6dfa8aacc63c29d834` |
| `tests/attack_s393a/test_attack_s393a_merge.py` | M | 210 | `ea121b02c556e15e22241556f794eb003fd5da0f7f14b5869505ffb3fea9e77a` |
| `tests/attack_s397a/test_resume_overlap.py` | M | 116 | `f8dfc528fcecdd3e3a327f38af60fde6f0baad90fd6f04f7ff58f2a6926440b3` |
| `tests/attack_s397a/test_s397a_attack.py` | M | 255 | `ffc0c489e3a17212f950a67164c21f6039b90506ba06123d316d21deeee1b64a` |
| `tests/attack_s411a/test_s411a_item8.py` | A | 46 | `c8eac274317a02efc9ba24af2247c191f3c8eeb5a36d32d670ad337ee5c6ddb5` |
| `tests/attack_s411a/test_s411a_lock_unit.py` | A | 437 | `c9978402cb06f428cd525032cadf442931450b12a71b20290201a03bef47d70c` |
| `tests/attack_s411a/test_s411a_runs.py` | A | 339 | `c458f5a25d8e80e25c0f8f9d3119e3362d17f803c907928a2707378cb626b47b` |
| `tests/attack_s418a/s418a_proc_locks_churn.py` | A | 113 | `d1e1207318cb9916a86a94d79feadeec8f9fbe0ba16f601a87c56b92cc55b75c` |
| `tests/attack_s418a/s418a_writes.py` | A | 402 | `1f8f3b68b5ffc33d83510138322eb79c6ad2b4be66db5ebaf1dbb466e10d8aaa` |
| `tests/attack_s418a/test_s418a_lock_unit.py` | A | 368 | `07fa65fe970682b5fb78d8cd58831e1baf8915df08529b21d35b65552b6c8cd8` |
| `tests/attack_s418a/test_s418a_p1_runs.py` | A | 176 | `51ffa493aac1dfcbd8a2b76be40d4123c31dc6f129ed1bad1ed0b0a9a6d414a1` |
| `tests/attack_s418a/test_s418a_proc_locks.py` | A | 101 | `110e6302fb11d031d4b7b9415610f6c998299c866cc5097e5b71b10b3208ef26` |
| `tests/attack_s428a/test_s428a_mutant_killers.py` | A | 111 | `da542c09f20fccc3683501353d40478ac2097f9d3f1990a077c06e1439ac13db` |
| `tests/b123_d4_lock_probe.py` | A | 408 | `1b541e62d87ad3fa1e9c1351b0c91363a47ffc91ab2e98a4c913098ae5f680f3` |
| `tests/b123_d4_s424a_fork_helper.py` | A | 186 | `6cc7926a97357da0454ea763dd3ee75c5c9015d150b2a0309c1109a7d4811358` |
| `tests/b123_d4_s434a_launch_helper.py` | A | 279 | `c8115bbb5fdc427b76deaefab2a21f49febb4be3500fbc5338e73185fde3a339` |
| `tests/test_step1_b123_d4_s409a_lock.py` | A | 926 | `0966be568a21480c9c6e8cdc98cb80d9b7632217d71c2f7315cf59085fb21280` |
| `tests/test_step1_b123_d4_s424a_ofd.py` | A | 448 | `baae0174f7b496fca734eaa2513c4633c463e0151fb4d8efbee01f48b017b630` |
| `tests/test_step1_b123_d4_s434a_launch.py` | A | 195 | `0bcd1274662f1875cc30d60b86a605d19b6a5383d70fd6c6351e1c0385f19f68` |
| `tests/test_step1_b123_d4_s434a_m10.py` | A | 100 | `ab341e221d2c23d1ea5dc49340173284a1cf84d576ea2fdd50c46d774e29eb6b` |
| `tests/test_step1_b123_published_trial_config.py` | M | 3149 | `7c7576b614222e36017ba55a7a00093dd3ffd4c5fa79fa8da14b48c9578bd9b4` |
| `tests/test_step1_b123_s370a_round.py` | M | 280 | `9db59316f83595af1245b95853536cbec9fe7614301f10232a2fa94676abc171` |
| `tests/test_step1_search_record_stage1.py` | M | 2105 | `927b11d89285ad73e5e96a4f5afc82b4ea5e01b48a86717560b045e37a58b445` |

LOCK = `utils/checkpoint_folder_lock.py`, WOIF = `window_optimizer_integration_final.py`, WO = `window_optimizer.py`, WOB = `window_optimizer_bayesian.py`. Line numbers are in the clone.

## What was built, in plain words

1. **One lock per checkpoint folder.** A Step 1 run takes a lock on `checkpoint.lock` in its folder, fresh (WOIF:1202) or resume (WOIF:1236). An `n_parallel > 1` run takes it before the partition children start (WOIF:3510, role `fresh-before-partitions`). It is held until the process ends.
2. **The lock kind is an OFD lock** (`fcntl` command 37, `F_OFD_SETLK`; LOCK:107, LOCK:297). Its fd is opened `O_CLOEXEC` (LOCK:397) and kept private to the module. Closing another fd of the same file does not drop it.
3. **A second process is refused at once**, rc non-zero, with a `REFUSED B148_CAUSE=checkpoint_folder_busy` line. The kernel names no pid for this lock kind. So the holder is named from the record the holder wrote into `checkpoint.lock`: pid, host, run id, role, start time, and whether that pid is still alive (LOCK:319).
4. **Refused before any work:** a checkpoint root not on a local filesystem (LOCK:268, no override); a kernel or filesystem that rejects the OFD call, or a non-Linux platform (`checkpoint_lock_unsupported`; LOCK:141, LOCK:178). There is no fallback to another lock kind.
5. **Fork.** An at-fork hook closes every held lock fd in a forked child (LOCK:200-227). A guard stops a fork during a take. So a partition child holds no copy of the lock.
6. **Self-check before writes** (LOCK:510): (i) this process is the one that took the lock; (ii) `checkpoint.lock` at the path is still the file it locked. It runs before each checkpoint flush (WOIF:871), at each trial start, at the end of trials, and before each write after the publication (WOIF:4743-4859, WO:1186-1517). It also guards every Optuna storage write of the run's study (LOCK:625-657; WOB:2426-2440). If the check fails, the process prints one REFUSED line and ends at once, rc 1 (LOCK:583). This is the one exception to D6.2's D2 contract (WOIF:808-819).
7. **`write_row_run_binding`** writes through its own temp file, `.<row>.json.<pid>.<random>.tmp`, created `O_EXCL`, then `os.replace` (WOB:478-517).
8. **Steps 2-6 readers take no lock.**

## Evidence

All of it is synthetic. Nothing here measures hit rate. No real dataset, checkpoint or study was opened.

- **Apply check (s540a, 2026-12-22).** `git apply --index` of the package on a fresh clone of `1cf593d`: no offsets, no fuzz. `git diff --cached 1cf593d` is `cmp`-identical to the package. The 26 paths hash as in `READY_s434a.md` section 9. Since `f7546c4`, 23 commits landed. Five change code (`92813f9`, `34caccf`, `590a7cb`, `6358dbd`, `0d55b28`), one `CLAUDE.md`, three only tests, the rest only `docs/`. Of the five, only `0d55b28` (F2, `miner/dataset_authority.py`) is on the Step 1 path. Its one `subprocess.run` moved from `:710` to `:1048` and is unchanged; the launch test calls it by name.
- **Launch inventory.** No new way for Step 1 to start a child since `f7546c4`. The 35 calls of `READY_s434a.md` section 4 stand.
- **Launch test** (`tests/test_step1_b123_d4_s434a_launch.py`): for each real launch call, the parent takes the lock, starts the child that way, and is SIGKILLed; a third process must then take the folder while the child still lives. s434a: 700 of 700 runs passed (35 cases x 20). s540a on `1cf593d`: 105 passed (35 x 3).
- **Suites, BASE `1cf593d` and NEW (BASE plus package), each test file in its own process and fresh clone** (`evidence_s540a/suites_table.md`). 90 files: the package's 17 test files and every test file that names a changed path. 53 green on both sides; 11 new files green on NEW; 21 red on both sides with the same failure lines (four of them name this box's missing pointer manifest, `kamrui`); 3 red on both sides with one more red check on NEW; 2 red on NEW only. The NEW-only reds: `tests/test_discovery_boundary.py` (its G-NONSCREEN check compares `window_optimizer.py` with registered landed hunks, and d4's hunks can be registered only once they have a commit); `tests/test_s172_threshold_propagation.py` (it executes `test_config` cut out of `optimize_window`, and d4's trial-start check there reads the closure variable `_d4_lock_dir`: `NameError`, gate G-ROUTE-A red, mutant M1 no longer killed); and three checks that compare the working tree with HEAD (Gate 22 in `tests/test_s172_phase4_coordinator.py` and through it `test_s172_phase5_d1_engine.py`; W-NO-WEAKENING in `test_gate12_cleantree_admission.py`). The owner decides these; nothing was changed.
- **The flipped probes.** `tests/attack_s397a/test_resume_overlap.py`, `tests/attack_s397a/test_s397a_attack.py`, `tests/attack_s393a/test_attack_s393a_merge.py` and `tests/test_step1_b123_s370a_round.py` pass on NEW (2, 11, 7, 6 passed). On BASE their old versions, which pin the overlap, pass.
- **The lock suites on NEW:** `test_step1_b123_d4_s409a_lock.py` 59 passed; `test_step1_b123_d4_s424a_ofd.py` 33; `attack_s411a` 1, 13 and 6 passed (1 xfailed); `attack_s418a` 33+17+2; `test_s428a_mutant_killers.py` 2; `test_step1_b123_d4_s434a_m10.py` 3; `test_step1_b123_published_trial_config.py` 530 passed on both sides.
- **Mutants** (s434a's driver, paths only changed; `evidence_s540a/mutants.out`): 26 of 28 killed on `1cf593d`, the same as s434a on `f7546c4`. The two survivors are K5 (no `O_CLOEXEC`; equivalent, CPython sets close-on-exec itself) and K5b-launch (lock fd made inheritable, against the launch test: every real `subprocess` call keeps `close_fds=True`, so the fd never reaches an exec'd child anyway).
- **From the build and refit, not rerun here** (`READY_s434a.md` sections 1, 7 and "Carried forward"): the refit's hunks equal the build's hunk for hunk; whole runs with no loss injected, 12 and 12 with lock churn, none killed, no REFUSED line; the after-publication sweep (each check's own write cluster lands, the next check stops the run); OFD probes on ext4 and tmpfs (VM101); the measured check-to-write window, 0.3-4 ms traced.

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1. One live run per folder.** Can two live Step 1 processes still both write one checkpoint folder: fresh, resume, or an `n_parallel > 1` run and its partition children? Look at the take sites (WOIF:1202, :1236, :3510) and the self-check (LOCK:510).

**Q2. Children.** Can any child that a real Step 1 run starts keep the lock after its parent is killed? The launch inventory is `READY_s434a.md` section 4; the test is `tests/test_step1_b123_d4_s434a_launch.py`. A C-level fork without exec is out of scope (L2).

**Q3. The D6.2 exception** (WOIF:808-819, RF:2405). After a lost lock, is any of the study database, `prng_analysis.db` or `optimal_window_config.json` still written, wherever in the trial the loss happens? Is the rule's text right?

**Q4. After the publication.** Is there a write after the publication with no check right before it (WOIF:4743-4859, WO:1186-1517)? The window between a check and its write is a stated limit.

**Q5. The Optuna guard.** Does `OPTUNA_STORAGE_WRITE_METHODS` (LOCK:625) cover every storage write the run makes through Optuna 4.4?

**Q6. d3's F2 limit.** Does d4 close the concurrent part of F2, and are the three flipped `..._until_d4` probes and `test_f2_closed_second_run_on_a_held_folder_is_refused` the right proof?

**Q7. The refusals and their text.** Busy, not local, unsupported, lost, storage error: is each refused before any write, and does each message say only what is true? Nothing reads the B148 causes yet: row B148 is open and not built (`TODO:398`), and WATCHER's `max_retries_per_step` defaults to 3 (`agents/watcher_agent.py:447`). The build record was corrected for this (`READY_s434a.md` section 5 (b)). The refusal texts in the code still say "WATCHER escalates this to the owner and never retries it" (LOCK:286, :381, :395, :416, :426, :522, :550; also LOCK:37, :109, :129 and WOIF:1019 in comments). Alpha has not changed them; the owner decides.

**Q8. Anything else in this diff** that should hold the commit.

## Stated limits (say if any is wrong)

- **L1.** A closed lock fd whose number is reused for the same `checkpoint.lock` passes the self-check. It needs a fault and then a second open of the lock file in the same process. By reading, no production code does that.
- **L2.** A child made by a C-level fork that never calls the lock module keeps the folder locked after its parent is killed. The BUSY text then does not name the holder. Out of scope by the owner's ruling. No such caller is known.
- **L3.** A second run in the same process takes the same folder without refusal. A Step 1 run is one process. It matters only to in-process callers such as test harnesses.
- **L4.** A refused re-take after the folder was renamed by hand first recreates an empty folder at the old path. The same shape is at the `step1_complete` marker's `mkdir`.
- **L5.** A truncated `checkpoint.lock` makes a BUSY refusal name no holder.
- **Limit U (the refit's order against U-34).** The take (WOIF:3510) runs before U-34's `_u34_open_allocation` (WOIF:3516). With the U-34 switch on, a refused `n_parallel > 1` run holds the lock until its process ends. With the switch off (main) nothing changes. That the refused process exits at once is from reading only. The timed check is on the U-34 activation list (row B169, `TODO:422`; RF:2756, RF:2782).
- **Carried from the build:** the window between a check and its write (0.3-4 ms traced; a hand rename or removal of `checkpoint.lock` inside it lets that one write cluster land, and the next check stops the run). Partition children run before `set_run_folder`. A child started by exec starts with an empty `_TAKEN`. Mutant K5 (no `O_CLOEXEC`) is equivalent, because CPython sets close-on-exec itself (PEP 446).
- **Not ruled:** a relative `PRNG_CHECKPOINT_ROOT` plus a `chdir` would make check (i) report a false loss. By reading, no `os.chdir` is on the Step 1 path.

## Not asked

d3's settings record (R1-R4, closed with B123), your R2 Q4 (L-B) and R1 Q6, Q9, the hand routes (RF:1444), B148's recovery (not built), WATCHER's handling of a Step 1 rc 1, B146, U-34 itself, real GPU or rig runs, and any hit rate.
