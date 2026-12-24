# X-B129-ROUND-A R1: Alpha review request. CODE review before commit (row B129 items 3 and 5 to 10: WATCHER loop-back round A, packages A-W and A-G, after fix round 1 of 2 and its attack)

Drafted by s736a, 2026-12-24; refitted by s741a, 2026-12-24, to the base `b7c5e93`, where B35 is landed. Nothing in this request measures hit rate, and nothing here is judged by whether a seed is found.

**Read this first.** The two packages stand on B35 r3 and on B119. **B35 r3 is landed** (`b7c5e93`, the base); **B119 is not landed**: the clone applies it first. Everything WATCHER does differently here needs the loop-back switch, and **the switch is off** (`watcher_policies.json:203`, `"mode": "off"`). The Gate 12 launcher change (A-G) is the one part that acts in both positions of the switch, by the owner's ruling on P5 (no switch named).

## Prior record

**Searches run** (s736a, at `53e23ae`; run again by s741a at `b7c5e93`, with the same counts and files). Command: `grep -rlE -- "<term>" S`, with S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. `TB_RULING_*` also covers `TB_RULING_REQUEST_*`.

| Term | Files | What the hits are |
|---|---|---|
| `take-over-window` | 3 | the to-do list (row B129), the Alpha request and your review of X-B109-LIMITS R1 |
| `idle WATCHER` | 1 | the Alpha request of X-B109-LIMITS R1 |
| `X-B129` | 0 | |
| `ROUND-A\|round A` | 0 | |
| `loopback_round_a` | 0 | |
| `s727a\|s731a\|s736a\|s721a\|s719a\|s716a\|s704a` | 0 | |
| `loopback_stopped\|safety_start_blocked` | 0 | |
| `gate12_coordinator_witness` | 0 | |

**This thread is new.** No request or review on round A exists in `docs/exchange/`.

**What already records the subject**

- `docs/TODO_CONSOLIDATED.md:411`, row B129: the list of what must be done before the loop-back switch goes on, items (1) to (13b). Round A is items 3 and 5 to 10.
- `docs/exchange/from_beta/X-B109-LIMITS_R1_BETA_REVIEW.md`: your Q6 (`:52`), Q9 (`:63`), finding 3 (`:71`) and finding 4 (`:73`). Round A was built to answer them (`R/prev/a1/READY_s704a.md`, prior record).
- `docs/drafts/watcher_b109_20261210/ATTACK6_s220a.md:36-74`: attack 6's breaks, which are row B129 items (6) to (10).

**Rulings.** Taken from `R/prev/ruling/RULING_lines_4470_4480.txt`, the lead's excerpt of the owner's ruling file (lines 4470 to 4480; the file itself is git-ignored and was not read).

- Owner, ruling line 4476 (2026-12-23): "P1 to P11: yes to every recommendation. P5 is the one to build with most care: no release, no `pkill`, exit 1 when the port is not this WATCHER's or WATCHER has exited, and the port match is exact (5700 must not match 57000)." P1 to P11 are in `R/prev/points/OWNER_POINTS.md`.
- Owner, same block, point 7: "Round A is two builds side by side (WATCHER items; the Gate 12 script), Claude-built, each attacked, Beta before commit. `gate12_launch.sh` is landed by the owner by hand. It launches when B119's refit has landed."
- Advisor, 2026-12-23 about 4:07 PM, as `BRIEF_s704a.md` quotes it: "Round A, question 1: closed as failed (the check's recommendation) unless the P1 to P11 brief says otherwise."
- Owner rule: at most two attack and fix rounds per item. One fix round has been used; one is left.

| Item | Label |
|---|---|
| Round A items 3, 5 to 10 | ALREADY RECORDED (row B129; ruling line 4476) |
| The form of the take-over name, P2 (a) (C1) | ALREADY RECORDED (ruling line 4476 on P2; `READY_s704a.md`, C1). Asked in Q3 |
| B1, G1, G2, N1 to N5 and their fix | ALREADY RECORDED in `R/attack1/ATTACK_s721a.md` and `R/fix1/READY_s727a.md`, not on main. NEW to Beta |
| A1, A2, N6 to N8 | ALREADY RECORDED in `R/attack2/ATTACK_s731a.md`, not on main. NEW to Beta. Open: Q1, Q2 |
| Limits L1 to L20 | ALREADY RECORDED in the READYs and attacks named below, not on main. NEW to Beta |
| The other worker-kill lines of `gate12_launch.sh` | ALREADY RECORDED (`READY_s716a.md:62`); they stay by ruling. Not asked |
| CHANGES A RULING | none |

**Not searched:** `logs/` and the owner's ruling file outside the lines above, VM101, SER8, the rigs, the private repository, project files outside the repository. `READY_s719a.md` (the build of item 7) is not in the repository; it is among the records (`R/s719a/READY_s719a.md`), for limit L14. No dataset, pointer, draw or ledger file was opened.

## Request

- **Review class: BEFORE COMMIT.** WATCHER code, and the launch path of counted runs (`gate12_launch.sh`).
- **Allowed answers:** `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence why) · `SUGGESTION` · `NEEDS EVIDENCE`.
- **Base commit:** `b7c5e937406c26d4aa9eed63fa8958b56e7a4204`. It holds B35 r3.
- **Where to read:** `~/tfm_worktrees/round-a-beta-r1-20261224` on VM101. HEAD is the base, there is no remote, and six diffs are applied and not committed: B119's four, A-W and A-G. B35 r3 is in the base. Records are under `docs/drafts/loopback_round_a_beta_r1_20261224/`, written `R/` below.
- **Boundary:** write nothing except your review file. Run tests only in a scratch tree under `/tmp`, made with `git archive HEAD` plus the applied files, holding only made-up files. Open no real dataset, pointer, draw or record file. Start no pipeline step, and never run `gate12_launch.sh` against the real tree or the fleet.

**Who built and who attacked.** Claude agents built it: s704a (the items that did not wait on a ruling), s716a (C2 to C5 as ruled), s719a (item 7), s727a (fix round 1). Claude agents that wrote none of it attacked it: s721a (before the fix) and s731a (after it). No one else has attacked the fix. Gemini did not take part.

### What lands, and how

| Package | Files | Landed by |
|---|---|---|
| B119 (`package_b119_land.diff`, `manifest_edit.diff`, `tests_only_s467a.diff`, `proposal_b35_manifest_test.diff`); B35 r3 is landed, `b7c5e93` | its own landing, before round A | its own record; not part of this review |
| A-W, `package_A-W_s727a.diff` | `agents/watcher_agent.py`; `tests/test_watcher_b109_round_a.py` (new); `tests/test_watcher_b109_loopback.py`; `tests/test_attack_s467a_b143_b144.py`; `tests/test_why_report_flags.py`; the three old attack files under `docs/drafts/watcher_b109_20261210/` (test-only proposals) | WATCHER by the owner's hand, the rest by script |
| A-G, `package_A-G_s727a.diff` | `gate12_launch.sh` (section 5 only); `scripts/gate12_coordinator_witness.py` (new); `tests/test_gate12_b109_round_a.py` (new) | the launcher by the owner's hand, with or after the witness script |
| `hand_landed_s727a.diff` | the two hand-landed files, the same lines again | |

A-W and A-G share no file and apply in either order with the same bytes (s727a; s731a).

### The files in the clone after the six diffs

| File | Lines | sha256 |
|---|---|---|
| `agents/watcher_agent.py` | 5930 | `b4c469c47f3eabeb4dbda74757616641525236608cec5443c8014edfc97d06ef` |
| `gate12_launch.sh` | 536 | `e0d6c3c0b96e119a74777f79f3aaa77118d2421b7165fccb906388968ebf3ec8` |
| `scripts/gate12_coordinator_witness.py` | 114 | `a7ad4683b80fa229c8c39de7dca5a8c5fa921f341e0857e24d03d0330a4e1064` |
| `tests/test_watcher_b109_round_a.py` | 1244 | `acbb5af8bcaba0a81deea49f306313e8906e862c9131828393b39596b6fa1f83` |
| `tests/test_gate12_b109_round_a.py` | 352 | `99e4d6efcdb6d605407cd2302034b2854ab21c65b486f7372e09db5519814cec` |
| `tests/test_watcher_b109_loopback.py` | 2452 | `e91a623b884688eef1ae3b8c8e910223bde3af0b0130b84aef2eb3a329a71c83` |
| `tests/test_attack_s467a_b143_b144.py` | 250 | `2d6aec889e992160c1cdda9dcfdf15b02e8fa6a16180be340ca6861c3024a021` |
| `tests/test_why_report_flags.py` | 1944 | `0fcbd5479ccf7f0617eda345620c946cf4a944d2dd44085c2eeae88e75205094` |
| `docs/drafts/watcher_b109_20261210/attack5_s211a.py` | 740 | `856876b1f9a3f6f24a4917480a525bc18e808c81caabe8a4c8705fbbbebd7ec7` |
| `docs/drafts/watcher_b109_20261210/attack6_s220a.py` | 615 | `823ee948b89cc474c02a5789afd17b9d7290af063841954edf6278ebfccdaf94` |
| `docs/drafts/watcher_b109_20261210/attack6_aux_s220a.py` | 166 | `94dff24be4c1169350fb8d37611d60452b99b85dbd51ebb1faa30f8a9491ed90` |

`agents/watcher_agent.py` and `tests/test_why_report_flags.py` also hold the changes of B35 and B119. Line numbers below are `agents/watcher_agent.py` as in this table.

### The records

These are the ones to read. Each input folder's `SHA256SUMS` covers its other files; the clone holds all of them.

| File | Lines | sha256 |
|---|---|---|
| `R/r3/READY_round_a_r3.md` | 149 | `71e84ec3a7c495673f30e60d7d1f7747eaa09646131190dab81c1e705dc6f1e4` |
| `R/r3/CHANGES_r3.md` | 51 | `76f6853b6dc0d8ed74da29c5e2403824f950368d5dac9245db379cdaff139804` |
| `R/r2/CHANGES_r2.md` | 18 | `90491da6145abe464642ef6eb35a12987cebe6375a60c8c8dc341ae2735bc662` |
| `R/fix1/READY_s727a.md` | 127 | `5f58859a8cf9d3d943920333b266227a5c48d69a3e11636da8d69898b6d72b2f` |
| `R/fix1/DELTA_FOR_ATTACK.md` | 23 | `4beb94c84079a096540f184649e2821c6e8c5f29ddc0cabab4c201ca695b0d69` |
| `R/fix1/package_A-W_s727a.diff` | 2759 | `e1478163fe48b254db943b2e4f59a553c8a140031fb3aa12176fe04198a1a166` |
| `R/fix1/package_A-G_s727a.diff` | 521 | `0556f32b8c4554643e1e89a6c314800b9c160d8c3acbac5f55a3cf29399852a5` |
| `R/fix1/hand_landed_s727a.diff` | 559 | `05fbcc13e0c81255140af7d38b048cb68129c2f1baa8678899c554d43f68706b` |
| `R/fix1/delta_since_s719a.diff` | 1035 | `9155cd8739922d8160d02a7f0774190252f7566b3e5a6392cbc02dea78002b24` |
| `R/fix1/SHA256SUMS` | 43 | `be20c5015938336d5aed5864998a2b0144ea72b9f8cb716ba08a57495809b423` |
| `R/attack2/ATTACK_s731a.md` | 152 | `de119f61978cf0db2c604d794f1d06ed48140a87f8c5e7ca729302ace9ccaffe` |
| `R/attack2/logs/after_stop.txt` | 74 | `ed8bcdda5e2a49d7ebbd6c27b9e3c0aeebe1bd307928f72f61872d7eea21bac2` |
| `R/attack2/logs/faults_ten.txt` | 10 | `c538703b1db5be97c1bd0521c604bac00fcaa988091228142bb9729bfe11900a` |
| `R/attack2/logs/faults_eleven.txt` | 11 | `0812b56068dcb4ac88e0f64b584986c008d974c92c5e536d8b07a4edee60552b` |
| `R/attack2/logs/owner_gap.txt` | 24 | `61134cdec01921eec6c6fd28019f4ae35a43f9a3d3cbd66fedd3b36faf056134` |
| `R/attack2/logs/b1_matrix.txt` | 1285 | `1d6b9e976298cb6ff6acf6c9384928b2f5a39c4388404d4bb3d19344597e4084` |
| `R/attack2/logs/g1.txt` | 93 | `8bdbac9c6cff013b82cfd6df01fe4227225f9a8e73c5eb6cdab45a0bde07aa15` |
| `R/attack2/probes/probe_after_stop.py` | 134 | `335c06813d9161f4f2320ad0bb147c7fb55dc50d0482cc559a5e5942ce58c14a` |
| `R/attack2/probes/probe_owner_gap.py` | 41 | `f84c86dd2ef0fe14aeb530704f71283268631d9ba9faf5be1ad463b65868104d` |
| `R/attack2/SHA256SUMS` | 30 | `1d87af0e9fe6a9cf826970049013ab560c865c46ca9b777fe43f680eb44734cd` |
| `R/attack1/ATTACK_s721a.md` | 179 | `1999ef0262140de385a6b402b9d36704d310dd363adbfbf057b5b658a4f84a62` |
| `R/attack1/SHA256SUMS` | 45 | `e77dd1404fce7d11734250f0b5b9a37e5fa5a30248440d491d770628c3c17d00` |
| `R/prev/a2/READY_s716a.md` | 119 | `fdfedb41336b4024195a94da8f4ab1999622167a9e780f67e058da3e05a7525f` |
| `R/prev/a1/READY_s704a.md` | 151 | `1d4ba4a9f60ea67dbf2968c52a680f52a9c2041523feeb295a1988bdce96c648` |
| `R/prev/points/OWNER_POINTS.md` | 43 | `40b331a34ba673e64eb7d5ac057ad670e3979ff65f3175f6e3f681b3b9fb230a` |
| `R/prev/ruling/RULING_lines_4470_4480.txt` | 11 | `f15a927d3d693cddde58a4b46284c18c9199354093f33bfe7065b2ddfda7a795` |
| `R/prev/b35/package_b35_land.diff` | 1202 | `5761d73470317c4a3311153bca9168f663f149d87f35c83125baf3bdf3bb23f7` |
| `R/prev/b119/package_b119_land.diff` | 1963 | `c30050fac363f3d61fc7ede73ab6a8525523321fb9a90bdf412068037740c19f` |
| `R/prev/b119/manifest_edit.diff` | 24 | `31a90c4fa614a6ef613184d65ba034ffe2a927ad2942bc6b47bd16abfd68a544` |
| `R/prev/b119/tests_only_s467a.diff` | 15 | `036feef6c421be9f8b16bec46246eff660bf4420eb1ec2e3c1297c0c9572bd28` |
| `R/prev/b119/proposal_b35_manifest_test.diff` | 28 | `5ab006bc4b13c48b80d982ff188ed61d5a768303130ff4abae9fbc0703240652` |
| `R/s719a/READY_s719a.md` | 126 | `9b35fe88445470c924b843e850f4c325b7b5ab94b6bf8865ed8d8e3d478e1aee` |

`R/r3/READY_round_a_r3.md` is s727a's READY with s731a's findings added (r2, `R/r2/CHANGES_r2.md`) and refitted to this base (r3, `R/r3/CHANGES_r3.md`); each CHANGES file lists its changes, old and new.

## What is built and what is not

| Item (row B129) | Owner's point | State | Where |
|---|---|---|---|
| 3, a start from Step 0 | P7: no early look-up | Step 0 runs; a refusal at Step 1 names Step 0 as done, exit 1 | `run_pipeline` (`:4491`), `_loopback_resume` (`:4283`) |
| 5a, exit code and request | P3: exit 1, the request archived as failed with the work done | a refusal after work is a failed run: exit 1, request archived `failed_by_cli` or `failed_by_watcher` with `work_done`; exit 3 and "stays pending" only when nothing was done | the readers of `work_done`: `:5277-5294` (approved requests), `:5813-5829` and `:5884-5886` (command line) |
| 5b, Gate 12 | P5: no release, no `pkill`, exit 1, exact port | section 5 releases only if the witness script returns 0 (every holder of exactly that port is this WATCHER or below it by the parent chain; looks twice); on any failure it writes the reason, stops its own sampler and exits 1. The kill lines of section 5 are gone, the "never bound" branch among them | `gate12_launch.sh:488-525`; `scripts/gate12_coordinator_witness.py` |
| 6, a window never scored | P4: halt, no loop-back | none of the window's own seeds scored: halt with the existing text, no loop-back | `own_seeds_scored` (`:1333`, `:4347`) in `_loopback_judge_started` (`:4331`) |
| 7, take-over by name | P2 (a): `--take-over-window <pid:start-time>` | taken only if that process still owns the window; the claim reads the window again under the lock | `_loopback_claim` (`:4071`), `_loopback_continue` (`:4140`), the option (`:5535`) |
| 8, full disk; idle WATCHER | P1, P9 | a lock file per WATCHER process, held while its run lasts. Lock free: the window is taken up. Held, missing or any doubt: refused | the run lock (`:1149-1190`), `_loopback_other_running` (`:4060`) |
| 9, refusal after work | P3, P8 | the run lists the steps whose child it started and the searches it replaced, in the text, the log line and the answer | `_loopback_refuse_start` (`:4207`), `_loopback_refused` (`:4244`) |
| 10, the offer fits the range | row B129 (10) | the offer is 2 up to the window's last step, at most 5; a take-over from a later step is refused before any step, exit 3 | the offer (`:1360-1364`), `_loopback_continue` (`:4140`) |

Lines and names re-read by s736a in the final file (sha256 in the table above); the attack records cite the earlier trees' lines.

**Fix round 1 (s727a).** B1: after the claim's answer and before Step 1 is noted or started, WATCHER reads the stop conditions again (shutdown request, halt file, safety check; `:4311`, `:4657`). G1: a start from Steps 2 to 5 with `--take-over-window` whose first look-up fails is refused, exit 3 (`:4193`). G2: one behaviour test for each of the 11 faults s721a planted that no test caught.

**Not built:** round B (row B129 items 1, 2, 4, 13b) and item 11. The other worker-kill lines of `gate12_launch.sh` (`:203-205` and four abort paths) stay, by ruling. P6 (a Telegram text for B137) is not in round A.

## The switch and its default

- `watcher_policies.json:203`: `"step1_loopback": {"mode": "off", ...}`. No package changes the file. Off is the default and the state on main.
- **Switch off, WATCHER equals the base:** the builders' 28 comparisons (off, absent, no file, unusable; run, run with the option, `--approve`, the poll, a failing step, a halted start), s721a's eleven cases and s731a's six. All equal in child commands, files, texts, log lines, output, request state and exit code; the control with the switch on differs.
- **`gate12_launch.sh` changes in both positions.** That is the ruling on P5, which names no switch.

## The proof

No test was run for this request. The evidence is the builder's and the two attackers' runs, on the same bytes as the table above (base `56515f3` for s727a, `a682fa7` for s731a; on main since, only B35's landing `b7c5e93` changed files of these diffs, and each of the 11 files B35 r3 changes has on `b7c5e93` the bytes B35 r3 gives; the six diffs apply on `b7c5e93` in order, checked by s741a with `git apply --check`).

| Run | Result | Who |
|---|---|---|
| `test_watcher_b109_round_a.py` | 117 passed (31 gates, 57 mutants, 28 switch-off comparisons, 1 coverage check) | s727a; gates and this fix's mutants rerun by s731a |
| `test_gate12_b109_round_a.py` | 41 passed | s727a, s731a |
| `test_watcher_b109_loopback.py` | 219 passed, its 136 mutants among them | s727a |
| `test_why_report_flags.py`; `test_attack_s467a_b143_b144.py` | 32; 26 passed | s727a; the first also s731a |
| `test_watcher_b143_b144.py`; `_proposal`; `s451a`; `s478a`; `s488a` | 61; 3; 15; 27 (+1 expected failure); 4 (+1) passed | s727a |
| `test_b35_step2_pin_default.py`; `test_b35_attack_s566a.py` | 87; 28 passed | s727a |
| B119's seven files | 7, 9, 10, 9, 17 (+1), 25 (+3), 17 passed | s727a |
| `test_b136_step5_all_families_failed.py` | 210 passed, in three parts | s727a |
| `test_watcher_applied_record.py`; `test_r19_score_carryover.py`; `test_step5_old_vmap_guard.py`; `test_flag_model_binding.py` | 45; 17; 33; 49 passed, 11 cases left out (they fit small real models) | s731a |
| `attack6_s220a.py`; `attack6_aux_s220a.py`; `attack5_s211a.py` | 28 red; 0 red; 55 red. No new red against s719a with the proposals | s727a |
| B1 through the real `main()` | 315 cases, each on the base, on s719a and on the fix: no step after a halt seen by either read (`R/attack2/logs/b1_matrix.txt`) | s731a |
| G1 with real failures | with the option: exit 3, no step, no halt file, one text naming the reason; without: as the base (`R/attack2/logs/g1.txt`) | s731a |
| Planted faults | s721a's 26: all caught after the fix (15 before). s731a's 11 against the new tests, in other forms: 11 caught. s731a's ten in the changed lines: 3 caught (L19) | s727a, s731a |

The 28 reds of `attack6` are comparisons with commit `3f1d274`; 20 are red because of what B143 and B35 changed, and the other 8 also because the test rig names each Step 2 study by the clock (s721a). The 55 of `attack5` are the same 55 as on s704a's tree.

**Not run by anyone:** `test_ch14_diag_land_defaults.py` (real Step 5 training on a made-up fixture); `test_stage4_miner_launch.py` (red until the launcher is committed: its check L-APPLY wants `gate12_launch.sh` equal to HEAD; rerun after the commit); the three suites that need VM101 (`test_gate12_cleantree_admission.py`, `test_gate12_gpu_gate.py`, `test_s172_d6_liveness_gate.py`); `test_why_report_flags.py` on s731a's ten faults. s731a did not rerun the other round A mutants, the mutants of `test_watcher_b109_loopback.py`, the three old attack files, or the B35, B136 and B143/B144 files. No real Step 1, coordinator, fleet or Telegram was used; halts and races were placed by stand-ins at chosen moments, which shows what can happen, not how often.

## Stated limits

Taken from the READYs and attacks named in each line. **A1 (L18) and A2 (L19) describe the code as it is; whether they may stay is open: Q1, Q2.**

- **L1** (s704a). Item 6 sees "scored" as soon as one seed of the window's interval has a scored row, also from an older search. A loop-back searches the same interval again, so a window that follows one can still be thrown away as before. Which search a row belongs to is round B (items 1, 2).
- **L2** (s704a). If Step 3 did run and scored none of the window's seeds, WATCHER now halts for a person, in this path only.
- **L3** (s704a). A step whose child could not be started at all counts as work, because `run_step` reports it like a failed child. Only a repeated Step 1 can reach a refusal after that. (s721a N3 and s727a N3 say the same.)
- **L4** (s704a; s716a: now for every window). A process that is in a later run holds its lock, so it still blocks its older window until that run ends.
- **L5** (s704a). With the switch on and no lock file possible, a full disk blocks as on the base. That is logged at the start of the run.
- **L6** (s704a). The descent of the real coordinator from WATCHER was read in the code and not run. s721a ran the witness against WATCHER's own Step child on a free port: pass; same port, another WATCHER pid: refused.
- **L7** (s716a). If an idle WATCHER starts a new run in the same instant as another start looks at its lock, both can take the window up. The ledger still lets only one of them open a new search. s721a: both run Step 3 of one window; no second search.
- **L8** (s716a). An idle WATCHER that could not make its lock file still blocks, as on the base. The refusal text names this case.
- **L9** (s716a). When the launcher gives up, its own WATCHER may still be alive. It is not stopped, as on main; it can bind later, and no fleet is released to it.
- **L10** (s716a). The witness looks twice and then the release starts. A coordinator that ends in that moment is not seen.
- **L11** (s727a's wording, after s721a N1). The name does not say which search. If the named process has moved on to a new window, that window is taken, provided the new search has the same PRNG and the same modes as this start. With others the start does not see that window: it takes nothing and is not refused. WATCHER does not check whether the named process is at work. See Q3.
- **L12** (as s721a ran it). An ordinary start beside a take-over: both write a note and both run Steps 3 to 5; no second search.
- **L13** (as s721a ran it). A read that fails after the note: the text says nothing was taken although the note is there; exit 3.
- **L14** (s719a, `R/s719a/READY_s719a.md`). "A take-over that cannot get the lock within 10 s is refused."
- **L15** (s727a). Without the option, a start from Steps 2 to 5 whose look-up fails still goes on, takes nothing and sends no text, as on the base. Only WATCHER's log has a line.
- **L16** (s727a). With the option, a failure after the look-up when no running WATCHER has the window does not refuse the run. It goes on and the window stays open, as before.
- **L17** (s727a, corrected by N6). A halt file that appears between the new read and the start of the Step 1 child is not seen until that step ends. The base has this gap before every step. When the window's own owner closes its window by halting, that halt cannot fall there. It can in one order, L20.
- **L18 (A1, s731a): an approved request is used up although nothing ran.** If the new read stops the run before any step has run, the request is archived as failed. A halt seen a moment earlier, at the top of the loop, leaves it pending. Approved request for Steps 1 to 3, no other WATCHER, halt after the first look: base and s719a run Step 1, archived as failed, exit 1; with the fix no step runs, and the request is still archived as failed, exit 1. Cause: the new stop (`:4657-4661`) does not set `safety_start_blocked`, which the callers read (`:5287`, `:5822`). The poll does the same and texts "Pipeline failed for approved request". Effect: the approval must be given again. No data is lost. s731a: "The halt must fall between two reads, so it is rare." Evidence: `R/attack2/logs/after_stop.txt`. See Q1.
- **L19 (A2, s731a): most of what the new read promises has no test.** Seven of s731a's ten faults in the changed lines turn no behaviour test red: F2 (the new read ignores a shutdown request), F3 (it ignores the disk and memory check), F4 (`blocked_by` is set after a shutdown request too), F5 (it happens only when the option was given), F6 (it comes before the refusal), F9 (it is left out when the search is complete), F10 (it throws away a window that must be judged). The code is right today, but a later change could undo it unseen. s731a calls F5 the most important. F6 and F10 were judged by reading. Evidence: `R/attack2/logs/faults_ten.txt`. See Q2.
- **L20 (N6, s731a).** If the owner passes its window between the first look and the claim and then halts at Step 6, after the new read, Step 1 starts beside that halt file; the base runs no step, because it halts on its older reading of the window. s731a: "That order of events is very unlikely." Evidence: `R/attack2/logs/owner_gap.txt`.
- **N4** (s721a, s727a). The text to the person says "the later steps have no recorded result"; "not scored" is only in WATCHER's log.
- **N5** (s721a, s727a). If the owner replaces its search between the first look and the claim, a start from Step 3 notes the closed old search and runs Steps 3 to 5 beside the owner without a word; a start from Step 1 halts. No second search is opened.
- **N7** (s731a). The log says "Safety halt detected" after a shutdown request (`:4658`). The rest of the line names the shutdown. Exit code 0 and no `blocked_by`, as on the base.
- **N8** (s731a). A complete search with a halt in that instant now exits 1. The base stops cleanly with 0. No step runs in either case.
- **Silent stop** (s727a, `DELTA_FOR_ATTACK.md` place 2; s731a section 2). The new stop writes no line in the decision log and sends no text. With too little disk or memory between the reads: no step, exit 1, no halt file, no text to a person; the base is as silent, after Step 1.
- **One difference from the base** (s727a). When the new read stops a start, the base would also have noted the window as failed; here the halt has already closed it, so no new note is written.

## Questions

Q1 and Q2 are open; Alpha has not settled them. One fix round is left. A "fix before landing" answer would use it; the advisor orders it.

**Q1. A1 (L18).** An approved request is archived as failed, and must be approved again, when the new read stops the run before any step has run. Fix before landing, or limit?

**Q2. A2 (L19).** Seven of the ten faults planted in the new read's lines turn no behaviour test red (F2, F3, F4, F5, F6, F9, F10). Fix before landing, or limit?

**Q3. The form of the take-over name (C1).** The owner ruled P2 (a): `--take-over-window <pid:start-time>`, without the search. s704a's build brief had `PID:STARTTIME:SEARCHID`, and s704a recommended that form because it closes a case that P2 (a) leaves open; L11 is that case. Is L11 a live objection to this landing, or a limit? A change of form would change the owner's ruling and goes to him.

**Q4. Your earlier points.** Round A was built to answer your finding 3 (`X-B109-LIMITS_R1_BETA_REVIEW.md:71`, Step 0 ran before an initial refusal), finding 4 (`:73`, Gate 12 does not consume a refusal), Q6 (`:52`, the unbound take-over) and Q9 (`:63`, a partly executed run gets code 3). Does it answer them, and is any part still open for round A?

## Not asked

Round B (items 1, 2, 4, 13b), item 11, the other worker-kill lines of `gate12_launch.sh`, and B35 and B119 themselves, which have their own records. Your review is independent and not binding; the owner decides.
