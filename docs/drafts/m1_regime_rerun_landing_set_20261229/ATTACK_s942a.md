**BREAK 0 · GAP 3 · NIT 4. The package can go on. I recommend taking the three GAP corrections first: about 14 program lines and 1 line in the test inventory, tried in `proposed_s942a.diff`. None of the three is a regression against R1 or main. GAP-1 came in with R1, and GAP-2 and GAP-3 are recoveries this round left incomplete.**

# ATTACK s942a: the short read of the third round of the regime rerun (package s936a, sum `b441ad2512de54a5`)

Base: `8313723` (`git rev-parse --short=7 HEAD`, checked first). Its code is the code of `9691f25`.
Inputs: `cd ~/s942a_inputs && sha256sum -c --quiet SHA256SUMS_lead` gave no output and exit 0, so all files match. The package sum was recomputed as `b441ad2512de54a5…`.
Scratch folder: `/tmp/s942a_work/`. It held the test trees `t_new` (package), `t_r1` (package minus the delta in `agents/watcher_loop.py`, which is R1), `t_fix` (package plus my proposal), `t_fA` and `t_fB` (planted faults), and `t_chk`. Each is a `git archive HEAD` tree. It also held a private git index and objects under `git_*` (in the style of `gitenv15.sh`) and pytest folders `pt_*`. I removed it at the end. Proof and scratch folders left after this job: none.
Nothing was refused or blocked. I made no commit, push, branch or stash, and ran no `git clone`, `git remote` or `git config`. There was no network or ssh. I read no dataset, pointer, draw, ledger or key file. No GPU job and no real step ran. Nothing was killed for memory. Every test command ran in the foreground, one at a time, under `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0` and `timeout 530`.

## Prior record

**Searches run** (read only, in this worktree at `8313723`). The scope was `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. Patterns, each with `grep -rlE`: `X-M1-REGIME-RERUN`, `decision_lost`, `practice_checkpoint_unbound`, `PUT_BACK`, `run6_after_reject`, `REGIME_PREV_UNKNOWN|previous_rejected`, `s936a|s942a`. I also ran `grep -n B236` in `docs/TODO_CONSOLIDATED.md`.

**Documents found:**
- Beta's review `docs/exchange/from_beta/X-M1-REGIME-RERUN_R1_BETA_REVIEW.md` (Q1 to Q6; a copy is in my inputs).
- The request `docs/exchange/to_beta/X-M1-REGIME-RERUN_R1_ALPHA_REVIEW_REQUEST_full_rerun_practice.md`.
- `docs/exchange/LEDGER.md` (the exchange line).
- `docs/TODO_CONSOLIDATED.md:35`: item 27 landed with the switch off, and row B236 is new.
- READY s936a from my inputs. Its limits L-Q1-sealed, L-Q1-rebuild, L-Q2-real and L-Q2-before-start, and its table "The same three kinds elsewhere", which names the two reads after the yes.

The other patterns had no hits in the scope.

| Item | Label |
|---|---|
| GAP-1: a kill after the old model's [6] sealed, behind an undone or failed rerun, ends STOPPED | NEW. It is in no document, and READY's tables do not name it. |
| GAP-2: one read error on `pending.json` while the decision is made again gives `decision_lost` for good | NEW |
| GAP-3: one read error on an earlier cycle's record while the decision is made again gives `decision_lost` for good | NEW. L-Q1-rebuild covers `check_policy=False` only, not `previous_rejected`. |
| NIT-1 and NIT-2: two clauses of the round are not held by any test (planted faults not caught) | NEW |
| NIT-3: `opened_by_ref` and the live `full_scoring.json` are read after the yes | ALREADY RECORDED (READY s936a, "The same three kinds elsewhere", the two rows marked "no: line budget"). I give only the worst result, as asked. |
| NIT-4: the live `bidirectional_survivors.json` stays old after a rerun | NEW |
| The Q1 b list of needed files, the Q4 to Q6 status, B203 OPEN, and actual attribution UNAVAILABLE | ALREADY RECORDED (READY s936a and Beta R1). Not raised again. |

No item changes a ruling.

**Not searched:** the ruling files under `logs/` (git-ignored), the host, SER8, the Kamrui, the private repository, project files outside the repository, any practice run of the owner's, and the map `MAP_s892a.md`.

## Findings

### GAP-1 · A kill after the old model's [6] sealed, behind an undone or failed rerun, stops the workspace even though the seal is right
- **Where:** `agents/watcher_loop.py:2462-2467` in the applied tree (`_reconcile_approval`, the rerun block). For a sealed cycle that block returns nothing, so the call falls through to the ordinary branches:
  - `A_INTERRUPTED`: `readback(…, recovering=True, steps=dec["steps"])` with steps `[1..6]`. `readback` (`:4066-4068`) then demands that the checkpoint belong to this cycle's Step 5, but the seal was made by the **old** model after the put-back. The result is `practice_checkpoint_unbound`.
  - `A_FAILED`: in practice, `STOPPED step_failed`.
- **Inputs:**
  - (a) The rerun is killed after the first three renames (decision whole, or lost). The next start puts the old files back and runs `run6_after_reject`. The old model's Step 6 child seals draw 2. The loop process is then killed before `_complete`, which in the test is the first `readback` in `_advance`.
  - (b) A failed rerun (`regime_not_copied`, a needed file missing). Then the same kill.
- **What happens:**
  - (a) Every later start answers 2: `STOPPED practice_checkpoint_unbound`. The runner says "Start a new practice workspace". The live files are the old ones, as they should be, and draw 2 has one seal.
  - (b) Every later start answers 2: `STOPPED step_failed`.
  - The decided rule says point 5: "by the road that a rejection takes". A rejection in the same state ends `COMPLETE_RECOVERED` (`:2480-2484`). So the record says a step failed when the cycle in fact sealed rightly, and the practice workspace is stopped for good.
- **How shown:** I ran it. Logs:
  - `logs/p2b.log` (probe `test_p2_kill_after_the_old_model_sealed[whole, dec]`)
  - `logs/p2c.log` (probe `test_p2c_…`)
  - `logs/r1_probes.log`: the same `practice_checkpoint_unbound` on R1. This came in with R1, not this round. On R1, (b) cannot be reached because R1 lets the missing file go live.
- **Smallest correction (10 lines, in `proposed_s942a.diff`):** in the rerun block, when the cycle is sealed and the regime journal holds a `PUT_BACK` line, the seal can only be the old model's [6]. The block then checks the decision (`_decision_refused`), runs `readback(recovering=True)` with steps `(6,)`, and calls `_complete`, as after a rejection. A `PUT_BACK` line is written only on the undo road, and after it no new model can go live because the same yes is refused.
- **With the correction:** (a) and (b) end `COMPLETE_RECOVERED` with three seals, seal 2 equal to seal 1, and the old files (`logs/fix_probes.log`, `logs/fix_p1c.log`).

### GAP-2 · One passing read error on `pending.json`, after a kill with `decision.json` lost, ends the cycle as `decision_lost` for good
- **Where:** `agents/watcher_loop.py:2417` (`_regime_decision_again`): `pend, _ = read_json(…pending.json)`. `read_json` turns an `OSError` into `(None, "malformed: …")`. `_pending_unbound` then answers `{"pending": "unreadable"}`, and the cycle is `STOPPED decision_lost`. This is the same kind of read that Beta's Q2 had corrected for `approval.json`.
- **Inputs:** a kill after two renames, `decision.json` lost, then one `OSError` on reading `pending.json` at the next start.
- **What happens:** the run answers 2, 2, 2 and ends `STOPPED decision_lost`. Draw 2 is never sealed, although the next read would have rebuilt the decision bound to the same `pending.json`. It is not a regression: R1 ended the same case `STOPPED interrupted`, with mixed files.
- **How shown:** I ran it (`logs/p2p4.log`, probe `test_p4_…[pending.json]`). On the same road, `c13_result.json`, the regime journal and `pre_seal.json` each refuse once and then recover rightly (`logs/p2p4.log`, `logs/p2c.log` P4b).
- **Smallest correction (2 lines):** `pend, perr = read_json(…)` and then `self._unreadable_refused(cdir, ("pending.json", perr))`. The existing refusal is used and nothing is written.
- **With the correction:** the run answers 2, then 0, 0, the cycle is `COMPLETE`, and the old model seals draw 2 (`logs/fix_probes.log`).

### GAP-3 · One passing read error on an EARLIER cycle's `cycle.json` or `decision.json` while the decision is made again gives `decision_lost` for good
- **Where:** `_regime_decision_again` calls `_replay_decision(saved=None)`. That works out `previous_rejected` again by `_prior_rejected_regime` (`agents/watcher_loop.py`, the function after `_replay_decision`). It reads every earlier cycle with `read_json`, and a read error there becomes `REGIME_PREV_UNKNOWN` (`"unknown"`). The rebuilt decision then differs from `pending.json`'s `decision_sha256`, so the cycle is `STOPPED decision_lost`. L-Q1-rebuild in READY speaks of the hold (`check_policy=False`), not of this link.
- **Inputs:** a kill after two renames, `decision.json` lost, then one `OSError` on the previous cycle's `cycle.json` (or its `decision.json`) at the next start.
- **What happens:** the run answers 2, 2, 2 and ends `STOPPED decision_lost`, with the detail `decision_sha256` different. Draw 2 is never sealed. It is not a regression against R1, for the same reason as GAP-2.
- **How shown:** I ran it (`logs/p5.log`, probe `test_p5_…[cycle.json, decision.json]`).
- **Smallest correction (3 lines plus 1 inventory line):** when the rebuilt decision differs **and** its `previous_rejected` is `REGIME_PREV_UNKNOWN`, the code refuses `CYCLE_RECORD_UNREADABLE` ("an earlier cycle's record could not be read …; the same command again"). Nothing is written. A genuinely damaged earlier record then refuses at every start instead of stopping; in practice both are a dead end until a person acts. In a different, readable case it still stops `decision_lost`. The new refusal site is listed in `tests/test_b140_loop_staged_name.py`.
- **With the correction:** the run answers 2, then 0, 0, the cycle is `COMPLETE` with three seals (`logs/fix_p5.log`), and b140 has 38 passed (`logs/fix_b140c.log`).

### NIT-1 · Planted fault A is not caught: the yes-to-pending check in the rebuild
- **Where:** `agents/watcher_loop.py:2421-2422`, the clause `pend["request_sha256"] != ap.get("request_sha256")`. I replaced it with `False` in tree `t_fA`.
- **Run:** `test_q1_two…`, `test_q1_a_lost…` and the four `test_q2_…` cases. All 6 passed (`logs/fault_A.log`), so no test holds this clause.
- **Worst result without the clause:** a `pending.json` that was rewritten whole (consistent in itself and bound to the same decision) is accepted, and the old model seals [6]. That is the safe road anyway.
- **Correction:** one test case that rewrites `pending.json` with one more field and its own sum recomputed, and expects `decision_lost`.

### NIT-2 · Planted fault B is not caught: `cycle.json` in the preamble's new refusal
- **Where:** `agents/watcher_loop.py:4258`. I dropped `("cycle.json", cerr)` in tree `t_fB`.
- **Run:** the four `test_q2_…` cases all passed (`logs/fault_B.log`).
- **Worst result, by reading:** when `approval.json` is readable, `reconcile()` reads `cycle.json` again at once and refuses an unreadable one (existing code). When `approval.json` is absent, N2 or the later `pending.json` read refuses. So the clause is defence in depth.
- **Correction:** one `_unreadable_once(…, "cycle.json")` case.

### NIT-3 · (Q3) The two values read after the yes, with their worst results (ALREADY RECORDED in READY; not corrected there)
- **`opened_by_ref`** (`_regime_clone`, `read_json(decision.json)[0]["regime_search"]`):
  - If `decision.json` is lost, or cannot be read once, the result is a `TypeError`. The rerun ends `regime_not_started` and the old model seals [6]. The person's yes is used up with no search, which is an honest record but a lost rerun.
  - If it is **changed** between the preamble and that line (only a hand edit can do this, because the approval holds the workspace), the search ledger records an `opened_by_ref` of another request. That is an untrue line in the search ledger.
- **The live `agent_manifests/full_scoring.json`** (`_regime_back`; the same kind of read at `run_steps` for Step 5's `step2_config`, `:3594`):
  - If a hand edit during the rerun renames `survivors` or `config` to a name the copy does not have, the rerun ends `regime_not_copied` with the old model, which is safe.
  - If the new name is one the copy does have (for example `bidirectional_survivors.json`, which Step 1 writes), that file goes live under the manifest's name. The file Step 3 actually used stays old, and the new model seals beside it. That is a mixed set, but only after a hand edit of a manifest while a rerun runs.
- **Correction:** READY's own, about 3 lines and 1 line.
- **Not a finding of this round:** the manifests copied into the copy at clone time are not bound by the yes either. That is the same as every step in main, because WATCHER reads the manifest again at each `run_step` (`agents/watcher_loop.py:634`).

### NIT-4 · The live `bidirectional_survivors.json` stays old after a rerun
- Step 1's manifest names `bidirectional_survivors.json` as an output (`agent_manifests/window_optimizer.json`, `outputs`). It is not on the needed list, so the old JSON stays live beside the new NPZ.
- No reader in the loop uses it live. By reading:
  - Step 2 reads it (`run_scorer_meta_optimizer.py:49,210`), but only in the copy.
  - Step 3 reads the NPZ.
  - Step 6 and Chapter 13's churn read `survivors_with_scores.json` (`chapter_13_diagnostics.py:59,1418`).
- A person or an audit tool that opens it sees the old survivors.
- **Correction, if wanted:** add it to `need`, or remove it, before the first rename.

## Answers to the questions

**Q1, the kill matrix.** All runs below are runs, not reading: `logs/p1a.log`, `logs/p1b.log`, `logs/p1c.log`, `logs/p2p4.log`.
- **Nine kill points × `decision.json` whole or lost, 18 runs, all right.** The nine points:
  1. before the `COPIES` line
  2. after it, before the copies beside
  3. at `_promote` with 0 renames
  4. after 1 rename
  5. after 3 renames
  6. after all renames
  7. before the checkpoint
  8. after it
  9. after `pre_seal.json`

  In every run the next start put back one whole old set, one seal was made for draw 2 (the old model's, equal to seal 1), the cycle ended `COMPLETE`, a lost `decision.json` was made again equal to the lost one as a dict, and nothing was left beside the live files.
- **A kill inside the put-back itself,** after one file was put back (decision whole or lost): the next start finishes the put-back, and the old model seals. Right.
- **`decision.json` and `pending.json` lost, or `decision.json` and `c13_result.json` lost** (at two kill points): `STOPPED decision_lost`. The old set is whole, nothing is sealed and nothing is mixed.
- **`pending.json` alone lost:** the cycle completes rightly.
- **`c13_result.json` alone lost:** `STOPPED BINDING_MISMATCH` with the old files (item 27's existing rule).
- **The one wrong ending found is GAP-1:** a kill after the old model's [6] sealed.
- **Can the rebuilt decision differ unnoticed?** I found no road. It must match `pending.json`'s `decision_sha256`, `_decision_binding` derives it a second time, and the yes must name `pending.json`'s `request_sha256`.
- **It can differ falsely, from a passing read error:** GAP-3.
- **Can `decision_lost` stop a cycle that main or R1 would have ended rightly?** No:
  - A `[3,5,6]` yes never counts as a rerun, because `ap.steps == [1..6]` and v1 lists are subsets of `(3,5,6)` (`agents/watcher_loop.py:72`).
  - A rejection has state `REJECTED` and no `steps`, so it never enters the rerun block.
  - Main and R1 ended every lost-decision, unsealed, interrupted cycle as `STOPPED interrupted`.

**Q1 b, the needed list.**
- **Nothing missing that is read.** By reading:
  - Step 6 reads `optimal_window_config.json` (`prediction_generator.py:218,245`), `survivors_with_scores.json`, the model and its record.
  - The next cycle's Step 3 reads the NPZ and `optimal_scorer_config.json` (`agent_manifests/full_scoring.json:118-119`).
  - Step 5 reads the scored rows. The Step 3 binding is in `need` through `_names` when it is there.
  - All of these are on the list.
  - The one Step 1 output not on the list is `bidirectional_survivors.json`, which no live reader uses (NIT-4).
- **Nothing named that an honest rerun may lack.** By reading:
  - Step 1 always writes the window (`window_optimizer_bayesian.py:1703-1706`, `finalize_incremental_output`).
  - Step 2 always writes the config (READY's table).
  - The database is copied in, or `open_search` makes it.
  - The pin and the binding are optional and are handled that way.
- **Not measured** with real steps.

**Q2, passing read errors and the "this yes was used" refusal.**
- **Covered by the package's own tests:**
  - `approval.json` on the approve road and at the loop's start (14 of 14 green in `logs/i54_new_q.log`). The search count stayed one, with no second seal.
  - `cycle.json`: by reading only, see NIT-2.
- **Refuse once and then end rightly (my probes):**
  - `pre_seal.json` (`logs/p2c.log` P4b).
  - The regime journal (`logs/p2p4.log`).
  - `c13_result.json` (`logs/p2p4.log`).
- **Wrong end of the cycle:** `pending.json` (GAP-2) and the earlier cycles' records (GAP-3). Both give a lost draw, but no second search and no second seal.
- **The reject road** uses the same preamble (reading).
- **Can "this yes was used" hold back an honest first yes?** Not by reading:
  - `pre_seal.json` is written only by `write_pre_seal_boundary` inside `run_steps` Step 6.
  - `swap-regime-<cycle>.jsonl` is written only by `_regime_clone` and `_regime_close` (through `_remove_clone`), and both run only after a yes.
  - The package's first-yes tests are green.

**Q3:** see NIT-3. One more value is not bound by the yes: the copied `agent_manifests/*.json`. That is the same as main, as stated in NIT-3. The policy bytes are now bound, and the package's `test_q3` is green.

**Q5, outside practice and with the switch off.**
- **Outside practice, nothing in this round differs from main.** By reading, every new line is under `self.practice_request`, or under `rerun` or `regime`, which need practice; line 2786 is a no-op when the context has no `write_back` key, which is the case outside practice. By run: `test_loop_real_mode` 83 passed (`logs/lrm_new.log`) and `test_watcher_loop_lane_a` 40 passed (`logs/lane_new.log`).
- **Inside practice with the switch off, two things do differ from main on purpose:** N1 and N2 (an unreadable `approval.json` or `cycle.json`, or a missing `approval.json` with evidence) refuse with the switch off too.
- **An old cycle whose saved context still has `write_back` goes on rightly** (reading). `grade_argv` adds the flag only with `practice_request`, `regime_policy` **and** `write_back` (`:1550`). The saved context's digest is over its saved bytes. Nothing compares a saved context with a fresh `c13_interface`.
- `test_b161_sealed_write_back`: 60 passed (`logs/b161_new.log`).

**Planted faults:** A and B, described in NIT-1 and NIT-2. Neither was caught.

## What I tried and found right
- The whole Q1 kill matrix above, and the put-back kill.
- `pre_seal.json`, the regime journal and `c13_result.json` read errors at the lost-decision start.
- The package's own Q1, Q2, Q3 and Q5 tests: 14 passed (`logs/i54_new_q.log`).
- The three required files are green on the package.
- The fix tree:
  - item54 rerun cases: 21 passed (`logs/fix_i54a.log`)
  - Q, write-back and switch cases: 19 passed (`logs/fix_i54b.log`)
  - Q1, Q2, kill and failed cases after the last change: 17 passed (`logs/fix_i54c.log`)
  - lane A: 40 passed (`logs/fix_lane.log`)
  - b140: 38 passed (`logs/fix_b140c.log`)
  - the probes: all green (`logs/fix_probes.log`, `logs/fix_p1c.log`, `logs/fix_p5.log`)
- `proposed_s942a.diff` applies with `git apply --check` on a fresh `git archive HEAD` tree plus the package, and the applied files are byte-identical to the tested `t_fix`.
- `logs/fix_b140b.log` is the red before the inventory line was added: `test_7_every_site_is_listed`, the new site not yet listed.

## What I did not try
- Real Steps 1 to 6, a real search or training, or a card. A real Step 1 that writes no window was not tried.
- A kill inside `_regime_decision_again` between its stop record and its message.
- `test_practice_loop_item54` whole. I ran only the `-k` cases above.
- `test_b140` on the package tree; READY reports it green.
- The forbidden list, which I did not touch.
- A comparison with a tree without the package. Every red I saw was explained by a probe or a planted fault, and was compared with R1 or with the fix tree instead.

## Files
- `ATTACK_s942a.md` (this file).
- `proposed_s942a.diff`: GAP-1, GAP-2, GAP-3 and the b140 inventory line. It is on top of the package. The package itself is not changed.
- `test_probe_s942a.py`: my probes. They import the item54 helpers and ran from the trees' `tests/`. They are not proposed for landing.
- `logs/`: every log cited.
- `SHA256SUMS`.

Path check before running: I grepped `test_practice_loop_item54`, `test_loop_real_mode`, `test_watcher_loop_lane_a`, `test_b161_sealed_write_back`, `test_item54_inputs` and `test_retrain_histories` for `/home/michael`, `distributed_prng_analysis`, `expanduser`, `Path.home` and for dataset, pointer and ledger names. Every hit was either inside a folder the test makes itself (`tmp_path`, `real`, `f["pub"]`, `r.root`, `B["pub"]`, `pd`, `game.out`) or a comment (lane A `:1578`, `:1793`). So all of them ran. The two git variables point at this worktree's own git folder, with a private index and object folder under the scratch folder.
