# l238a: documents set 5, the short read (2026-12-27)

Base `72128a7` (`git rev-parse --short=7 HEAD`, first command, matched; `git cat-file -t 72128a7`: commit). Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/l238a_inputs`: exit 0, no output. Read by somebody who wrote none of the set. Words only; no program that TFM runs was changed. Nothing here measures hit rate.

## Prior record

**1. Searches run** (in this worktree at `72128a7`):
- `git grep -n -i -E 'api credit|SUSPENDED by the owner|item 47' -- docs/TODO_CONSOLIDATED.md docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md CLAUDE.md`: only `CLAUDE.md:431` (the API-agent rule); no line for the three holds.
- `git grep -n -i 'item 28' -- docs/`; a search for "four answers" / "four questions" in `docs/TODO_CONSOLIDATED.md`: only `:63` (Gemini's four questions on B196) and `:348` (four owner questions of plan section 8, outcome-known log). No row names four owner answers for the gate's apply switch.
- `grep -n -i 'selfplay\|practice run' docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md`: numbers 47 (`:1494`), 49 (`:1516`), 51 (`:1541`).
- `sed -n 205,255p watcher_policies.json`; `configs/walk_forward_gate.json:6`; `ls configs/real_stream.json` (not there); `scripts/practice/run_practice_loop.py:178-211`, `:700-725`; `git ls-files observation_console`.
- `git cat-file -t` and `git merge-base --is-ancestor` for `1238a39 f538d1a c46c784 315f5d7 e08f9ba 80747a8 c380e5f 34547f1 1354f9e 8156bda f8bedee c832b4f f7546c4 da96766 d6b2e54`: each a commit on main.
- Code read by line for "the rest": `run_scorer_meta_optimizer.sh:260-280`; `utils/step2_config.py:85-93`; `meta_prediction_optimizer_anti_overfit.py:84`, `:1440-1466`, `:3058-3082`, `:4160-4200`; `agents/watcher_agent.py:1328-1332`, `:2925-2988`; `chapter_13_orchestrator.py:1565`; `run_step3_full_scoring.sh:1580`; `agent_manifests/full_scoring.json:105-109`; `docs/THRESHOLD_GOVERNANCE.md:69`, `:111`; `git grep _record_training_incident`; `docs/TFM_PROJECT_FACTS_SKILL.md` for EXEC-PIN-1 and SR-3; `ls utils/feature_contract.py scripts/diagnostics/step2_*`.
- The searches of l236a and l237a over the scopes of the rule are in `PAGE_l236a.md` "Prior record"; they were not run again.

**2. Records found that decide or record the subject:** `docs/TODO_CONSOLIDATED.md` section 0 (`:266`, the priorities of 2026-12-26, 11:12 AM, and the ruling of 2:52 PM), rows B8, B22, B32, B41, B129 (`:528`), B136, B169, B203, B225, B234 to B240, A26, item 7 (`:316`); `CLAUDE.md:122`; the Beta texts 47 to 57 above; the M1 table in short (`~/l238a_inputs/m1/M1_STATE_20261226.md`, a guide).

**3. Labels.** Every finding below: `ALREADY RECORDED` as a fact on main (cited), `NEW` only as a correction of the set's words. The state of correction 2 of 2026-12-27, 9:10 AM: from the brief of l238a (the advisor's words); not seen in a tracked file. `CHANGES A RULING`: none.

**4. Not searched:** the host, the rigs, SER8 and its archives, the private repository, `logs/e2e_session/` (not on this machine: `OWNER_RULING_four_track_lanes_20261209.txt` was looked for under `/home/michael/distributed_prng_analysis/logs/e2e_session/` and is not there), `claude/M1_TABLE.md` (a project page), the sessions' boards, correction 2's package.

## Findings

### BREAK 1. Point A calls the retrain by itself working, and on main its switch ships off

- **Sentence (S0, A):** "Works, in the practice workspace on made-up draws: TFM predicts, seals, grades and retrains by itself, checking a retrain against the live model first."
- **Proof:** `watcher_policies.json:229-231` `"trigger_approver": {"retrain": "person"}`; `scripts/practice/run_practice_loop.py:184-185` (`if approval.selected(policy) != "watcher": return`: at `person` a practice run installs no live model and nothing retrains by itself); row B129 note of 2026-12-26 on `c380e5f` (`docs/TODO_CONSOLIDATED.md:528`): "The second practice run turns it on in its own workspace, with the owner's separate yes (2026-12-25 1:21 PM)", and on `80747a8`: "WATCHER still approves nothing: both switches are off". Predict, seal and grade are on in practice; the retrain by itself is on only in a workspace where it was switched on for that run.
- **Corrected:** "Works, in the practice workspace on made-up draws: TFM predicts, seals and grades by itself; it retrains by itself, checking a retrain against the live model first, only where WATCHER's approval is switched on in that workspace with the owner's yes for that run (on main `trigger_approver.retrain` ships at `person`)."

### GAP 1. The state of correction 2 is out of date in three places (S0, S2's first M1 line, BUILD)

- **Sentences:** S0: "built; two fix rounds done, and a third small one authorized ... (at most 541 program lines); then a read by somebody else, the tests on SER8 and VM101, Team Beta and his yes. It is not on main." S2: "being built, not a start. Next: its third small fix round, ...". BUILD: the same as S0. And "Next: correction 2" in points A and C.
- **Proof:** the advisor's state of 2026-12-27, 9:10 AM (brief of l238a). `git log --oneline --grep='orrection 2' 72128a7` finds no commit: not on main, as the set says.
- **Corrected** (S0 line): "Correction 2 of the training alignment, 2026-12-27, 9:10 AM (the advisor): built; its rounds are done; the frozen package has 541 program lines in all, counting the console's note; read by somebody else; tested on SER8, the Kamrui and VM101, and no failing test is left that it causes; handed to the owner for Team Beta. It is not on main: it waits for Team Beta's answer and the owner's own yes." BUILD says the same, short. S2: "(M1 item 63), 2026-12-27: not a start; built, read by somebody else, tested on SER8, the Kamrui and VM101, handed to the owner for Team Beta; not on main, it waits for Team Beta's answer and the owner's own yes". A and C: "Next: correction 2, which waits for Team Beta's answer and the owner's yes".

### GAP 2. "Four owner answers" for the gate's apply switch stand in no row

- **Sentences:** S0, C: "On main but off: the walk-forward gate's apply switch, until its first real test and four owner answers." S2: "The walk-forward gate's apply switch (M1 item 28; row B203) — the owner (four answers), after its first real test".
- **Proof:** the switch is off (`configs/walk_forward_gate.json:6` `"apply": "off"`). Row B203 (`:602`) names no owner answers; the item 7 row (`:316`) says the finish line is the first real test, Step 2 off against on, slice A, with apply on, and "each switch-on is the owner's go". The four answers come only from the M1 table in short (item 28: "four answers of the owner"); no row on main names them.
- **Corrected:** C: "until its first real test and the owner's go (the four owner answers that the M1 table names are in no row)". S2: "— the owner's go, after its first real test (the four answers that the M1 table names are in no row)".

### GAP 3. A start of "the rest" is already done on main: B6

- **Sentence (S2):** "B6: record a `--dropout` override, as R-22 does (whether that is already done was not checked)"
- **Proof:** `meta_prediction_optimizer_anti_overfit.py:4166-4181`: when `--dropout` reaches the neural net, the final-fit record holds `overrides["dropout"] = {"source": "cli --dropout", "requested", "trial_sampled", "in_force", "clamped"}` and the chosen side shows the setting in force; it goes into the sidecar (`:4591-4592`). Its lines come from `d6b2e54` (2026-12-07, "Land 6: R-22 Step 5 final-fit settings reach the final fit ..."; `git log -L4176,4182`). The trial identity also records `nn_dropout_override` (`:3079`). The row's ask, by its note of 2026-12-07 20:34: "Record it, as R-22 R2 does".
- **Corrected:** "B6: record a `--dropout` override, as R-22 does: on main already, read 2026-12-27 (`final_fit_settings.overrides`, `meta_prediction_optimizer_anti_overfit.py:4166-4181`, from `d6b2e54`); left: the row's closing line". The row itself is not closed by this read.

### GAP 4. The three holds in no row have no tracked line with the owner's words

- **Sentence (S0):** "Held across the tracks, and in no row of this list: M1 item 47 ..., item 45's power side with every rig power setting, and no Claude or Codex API credits until the owner says so (from the M1 table of 2026-12-26)."
- **Proof:** the `git grep` of the Prior record finds no tracked line for any of the three; the ruling file is not on this machine. The sentence names its source truly; it does not say that no tracked file holds his words.
- **Corrected:** "(from the M1 table of 2026-12-26; no tracked file holds his words for these three)".

### NIT 1. B1's "three fixed addresses" is out of date in part

- **Sentence (S2):** "B1: delete the Step 2 launcher's code push to three fixed addresses; fix or remove `--legacy-scoring`"
- **Proof:** `run_scorer_meta_optimizer.sh:266-272`: the push targets come from `step23_endpoints.py remote-hosts` (the execution set); the three addresses stay only with `TFM_RIG_PROFILE=config`. The push itself is still there (`:278-280`), so the start stands.
- **Corrected:** "B1: delete the Step 2 launcher's code push (its targets come from the execution set; the three fixed addresses stay only with `TFM_RIG_PROFILE=config`, `run_scorer_meta_optimizer.sh:266`); fix or remove `--legacy-scoring`"

### NIT 2. The TensorBoard note gives the owner's answer in other words

- **Sentence (note TENSORBOARD):** "The owner said no TensorBoard on 2026-12-07 at 20:34"
- **Proof:** row B22 (`:420`): "[2026-12-07 20:34 owner: yes to the lead's answer: ... Q7 no TensorBoard; ...]". The owner's word was yes to the lead's answers.
- **Corrected:** "On 2026-12-07 at 20:34 the owner said yes to the lead's answers, Q7 among them: no TensorBoard (...), recorded on row B22,"

### NIT 3. The count script: three rows by one word each (no change)

- `count_rows_l236a.py` on the edited list prints the sentence that stands in section 1, word for word (see below). The rule "closed unless the same part says it stays open" moves 10 rows (probe: the same script with that test switched off); 9 of them are rightly open (B161, B166, B222, B236, B238 and others off or with work left). One is not: **B196** (`:611` of the edited list) is "DONE `7fae296`", and the "stays open" in it is about another row ("The row on the deeper fold clamp (S124) stays open"); it is counted UNKNOWN, open.
- The open words take "stays open" and not "stay open": **row 8, practice streams** (`:353`, "the switch register (PRAC-4) and the scout stay open") and **B163** (`:577`, "Weak spots (a)-(d) stay open") are counted DONE.
- "BULK OFF GIT" is read as a switch that is off: **C12** and **C22** are counted UNKNOWN; without it they are CLEANUP. Open in all is not changed by these two.
- Net: by these lines, open in all would be 321 and DONE 144. One arguable row each, not a rule that moves many. The count stays as the script prints it.

### NIT 4. Smaller doubts (no change)

- S0 B, "Next: building the search with several windows": row B32 is the search with several trials of switched Step 1 (`:430`); S2 says "several trials". Each trial is one window, so both may be meant.
- "Held: every selfplay round": the owner's words with a line hold the first round (`:266`, item (5), "whose first round waits for the alignment"; row B41, "the first play needs the owner's yes"); Team Beta's text 51 (`CHAT_BETA_MESSAGES_20261224.md:1541`) says "independent Selfplay remain held".
- Rows A14 (UNKNOWN; its words ask the owner to rule on the CLAUDE.md text) and B113 (FLEET by the words "real data") could be read otherwise.
- The edit is run with `--date 2026-12-26`, so its top line says "where TFM stands on 2026-12-26"; correction 2's lines are dated 2026-12-27 by their own words.

## Point by point

1. **Section 0.** Held against `72128a7`: predict, seal and grade in practice (`e08f9ba`, `scripts/practice/run_practice_loop.py`); attribution `loop_attribution` `practice` (`watcher_policies.json:219-222`); random control `practice` (`:225-227`); training history "on in practice" (`1238a39`); correction 1 (`c46c784`, diagnostic programs); one play by one command (`315f5d7`; nothing in `agents/` names `play_once`); U-34 off (`f7546c4`); `loop_real_mode` off (`:239`); `configs/real_stream.json` not there; the gate's apply off; the receiver on main and not installed (`observation_console/ingest/metric_receiver.py`, its unit under `ingest/systemd/`); "Not yet calibrated" (row B118, the owner 2026-12-25 5:49 PM, quoted there); the holds of 11:12 AM and 2:52 PM (`:266`). True as written, but for BREAK 1, GAP 1, GAP 2 and GAP 4.
2. **Correction 2:** put right in S0, S2 and BUILD (GAP 1).
3. **Section 1.** The script prints, on the edited list: "open 320 in all (203 with a column, 117 without); 45 not decided by their words; PARKED 10; closed 152 (DONE 145, of them 1 RECORDED by a dated note; SUPERSEDED 7); 527 rows." The same as the sentence that stands there. At `da96766`: 418 rows; since: 110 added (49 closed now), 12 closed, 1 not found again, as section 1 says. **25 rows read whole** (every 21st row, from the 10th): `:311` grading link DONE, right; `:332` Step 0-6 pass DONE, right; `:353` practice streams DONE, wrong (NIT 3); A14 UNKNOWN, arguable; B9 DONE, right; B30 UNKNOWN, right; B50 DONE, right; B71 DONE, right; B92 DONE, right; B113 FLEET, arguable; B134 HAND, right; B155 CLEANUP, right; B176 HAND, right; B196 UNKNOWN, wrong (NIT 3); B217 UNKNOWN, right; C1 UNKNOWN, right (its records are listed; the folder waits for the owner's word); C22 UNKNOWN, CLEANUP by its words (NIT 3); C43 CLEANUP, right; C64 DONE, right; section 3: `HARNESS-LEDGER-ORDER-1` REVIEW, vmap batching REVIEW, Chapter 2 VIR-6 NONE, D6.3 REVIEW, BoTorch REVIEW, throughput metrics REVIEW, each by its "Waits on" cell, right.
4. **Section 2.** M1 and M2 lines held against rows B8 (`chapter_13_orchestrator.py:1565` default `legacy`, open), B129, B136 (`meta_prediction_optimizer_anti_overfit.py:84`, `watcher_policies.json:250`, `agents/watcher_agent.py:1330`: as the note says), B139, B145, B161, B176, B203, B213, B214, B225, B234 to B240, B78, C25, B32, B37, B40, B41, B104, B148, B169: each still open, and "who has to say yes" is what the row says, but for GAP 1 and GAP 2. **The rest, 24 rows read whole:** A4 (no `scripts/diagnostics/step2_diagnostic_harness.py`), A5 (no `utils/feature_contract.py`), A12 (only `_v1_0` on main), B1 (NIT 1), B4 (`max_offset` still searched, `run_scorer_meta_optimizer.py:66`), B5 (the fingerprint holds windows, count and file name only, `meta_prediction_optimizer_anti_overfit.py:1454-1460`), **B6 (GAP 3)**, B87, B94 (not checked, as it says), B95 (a preflight error still lets the step go on, `agents/watcher_agent.py:2986-2988`), B96 (no `ConnectTimeout` in `run_scorer_meta_optimizer.sh`), B121 (no `built_with` for XGBoost), and in section 3: "Chapter doc sync" (partly done, as it says), "Chapter 14 Phase 4" (no `def chart_` anywhere; not checked against `/training`, as it says), "Skill revision owed" (no EXEC-PIN-1 or SR-3 in the fact file), "Step 0 (TRSE) has no chapter", "sklearn feature-name warnings" (no `filterwarnings`), "P0-A" (partly done, as it says), the three documents never written, "`run_with_config`", "`_record_training_incident()`" (defined at `agents/watcher_agent.py:2656`, called only in two patch files outside `agents/`), "the floor `< 46`" (`run_step3_full_scoring.sh:1580`), "`full_scoring.json` declares 26 GPUs" (`agent_manifests/full_scoring.json:105-109`), "`THRESHOLD_GOVERNANCE.md`" (`:69`, `:111`). Each is still open on main, but for B6. **The three rows taken off:** B130's proof stands (`docs/TODO_CONSOLIDATED.md:357`, `CLAUDE.md:122`: v1.2 "is historical"); the TensorBoard row's proof stands (row B22 `:420`, Q7; NIT 2 for its words); the launcher notes' proof stands (`:980`, "not TFM code — the API-agent launcher").
5. **The edit script.** On `72128a7`: `--check` exit 0; applied once, exit 0; a second time, and `--check` on its own output: "STOP, nothing written: this edit is already in the list", exit 1. Old text: of the 1,255 old lines, 1,249 stand word for word in the new list; the other 6 hold their old text whole with words put in front or inside: the top line of documents set 4 (its "at this commit" becomes "at `72128a7`", the commit it landed in), the count of 2026-12-07 (a heading in front), and the rows B130, B136, the TensorBoard row and the launcher notes (one bracketed note put in a cell). `diff` shows only those places and the inserts after the headings of sections 0, 1 and 2 and after the line of 11:12 AM. sha256 of the list as l237a left it: `1c5d4502db12f4d85fa40f3594dee094b365b2dfa762eb6bb6d296c476e833d7` (matched); as this read leaves it: in `READY_docs5.md`.

## Limits

- Line numbers of `docs/TODO_CONSOLIDATED.md` are at `72128a7`, except in NIT 3 and in point 3's 25 rows, which are lines of the edited list (the same in the list of l237a and in this one).
- One read, by words and by the named lines on main; not a new audit of the backlog. Section 2's "rest" was read in 24 of its 47 rows; the others were not held against code.
- The state of correction 2 is the advisor's, from the brief; its package was not read.
- Nothing of items 45 or 47 ran; no training, no GPU, no pipeline step, no network, no ssh.
