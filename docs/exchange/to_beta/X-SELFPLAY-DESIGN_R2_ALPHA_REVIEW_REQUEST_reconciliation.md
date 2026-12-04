# X-SELFPLAY-DESIGN R2 - Alpha to Beta: reconciliation of the existing selfplay work, and what happens to your R1

## Prior record

- **The file under review carries its own prior record** (searches, sources read in full, labels, what was not searched): `/home/michael/tfm_inbox/land_recon_20261203/RECONCILIATION_SELFPLAY_20261203.md`, sha256 in the Request section. It is outside the repository until the owner lands it at `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md`.
- **Searches behind it:** four read-only agents on VM101 at `2aa1d7c` (`~/.local/state/api-agents/runs/20261203-2021*-s91[a-d]-recon/report.md`): every branch and worktree file compared with main (`git diff --quiet main origin/B -- F`); rows LL-1 to LL-18 and CD-17 by grep of their setting names on main; the 117 `logs/e2e_session/OWNER_*.txt` files by `grep -l` on selfplay, alpha, tempest, cheap screen, thousands, practice, test lottery, learning loop, window, proposer, promote; every route by which a setting reaches Steps 1-6. Lead spot-checks on the public clone at `2aa1d7c` are listed in the file.
- **Governing records found since R1 (the lead missed them in R1):** `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md` and its landing `bd5eb56`; `PLAN_CH14_LEARNING_LOOP.md` on `origin/ch14-learn` (rows LL-1 to LL-18); `READY_LOOP_SELFPLAY_20261123.md` on `origin/selfplay-nn`; `DESIGN_PRACTICE_STREAMS_20261123.md` on `origin/practice-streams`; project documents `NOTE_ALPHAGO_LOOP_FOR_SELFPLAY_20261121.md` and `NOTE_TEST_LOTTERIES_AND_SEPARATION_20261127.md` (not in the repository); `OWNER_GO_cheap_screen_20261123.txt`; `OWNER_RULINGS_pending_list_20261124.txt:2,13,31`.
- **Your R1 finding 1:** accepted. The three records you named are listed in the file as not yet read by the lead. **Your R1 finding 2:** accepted; B2 is ALREADY RECORDED as audit B14.
- **Labels:** the inventory is ALREADY RECORDED at its sources. NEW as written facts: no WATCHER manifest entry for `step1_objective`; the to-do corrections in the file's section 10. CHANGES A RULING: none.
- **Not searched:** as the file says; also the three records of your finding 1.

## Request

- Date 2026-12-03. From Team Alpha to Team Beta. **Review class: documentation** (after-commit class). Nothing is committed. Base `2aa1d7c`.
- **File under review:** `/home/michael/tfm_inbox/land_recon_20261203/RECONCILIATION_SELFPLAY_20261203.md`, sha256 `61d9617ff106b50072f27caa62399724678a9e8416a2a5cbd76254f34f463cbc`.
- **Owner's words, 2026-12-03 20:40 PST:** "Give it to Beta via relay. It should go in the repo also. We also need to fix the master todo list as it is false." Of the unlanded selfplay and practice-stream work he added: "And it needs landed!"
- **Why this round.** After R1 the owner said he was sure this had been discussed and written down before. It had: the AlphaGo note (11-21), the cheap screen (11-23, landed 11-24), the practice-stream design (11-23), the learning-loop plan (11-23), the owner-intent document (11-24) and the test-lottery note (11-27). In chat you then asked for a reconciliation of the existing work, with no new design. The file is that reconciliation.
- **What happens to R1.** Your Q4 objection is accepted as labelled: no discovery play reads real history until one reservation file and a trimmed, verified dataset copy exist (the file's section 8, step 2). Your Q3 and Q5 suggestions (a bounded report-only replay first; keep lineage and the trend record; drop the one-field proposer as the main search) stand as input to the landing work. Alpha's R1 build sketch C1-C6 is withdrawn in favour of the existing designs.
- No hit rate is measured or claimed. Every test figure in the file is a CPU fixture result as its note records it.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (five)

Q1. **The inventory.** Are sections 1 to 4 and 6 of the file accurate at `2aa1d7c`? Name any status that is wrong, and any existing design, branch or landed piece that bears on selfplay and is missing.

Q2. **The open questions.** Section 5 gives the three cheap-screen questions and their status (Q1 partly answered, Q2 answered, Q3 open) and lists the other open owner questions. Is any status wrong, or any open question missing?

Q3. **The path.** Section 8 orders the work: run 1; the dataset boundary; a first real screen run and one confirmation, on code already on main; then the lane 3 landings, selfplay's own sieve call, continuous running, the gate, practice streams. Is that order sound? What must move, and is anything in it a new design where an existing one should be used?

Q4. **Landing the branch work** (owner: "it needs landed"). Which pieces can be rebuilt on main and landed default off as they are (the trend record CD-17, the lineage fields LL-13, the practice-stream library), and which need rework first (the hit validator LL-12, the proposer LL-14)? Which review class does each fall in?

Q5. **The to-do corrections.** Section 10 lists the rows of `docs/TODO_CONSOLIDATED.md` to correct. Are the corrected statements accurate, and is any other row of that file contradicted by this inventory?
