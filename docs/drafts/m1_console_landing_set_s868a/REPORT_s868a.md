## Prior record

Searches, labels and what was not searched: as in `READY_console_land.md`, "Prior record", the same session. In short: the package, its limits and the three rows ALREADY RECORDED; the landing form, the to-do edit and the changed words of `docs_behind/` NEW; CHANGES A RULING: none.

# REPORT s868a: the landing set of the console

HEAD `53f2404`. `sha256sum -c --quiet SHA256SUMS_lead`: no complaint, exit 0.

- **Package:** `package_console_land.diff` is `package_l198a.diff`, byte for byte. It applies without a shift on `53f2404` and behind the documents set (its three diffs, `wording_edit.py`, its to-do edit), with the same 11 files after it.
- **Tests:** all 13 console test files green, once each, one process at a time, foreground; highest memory 0.49 GB (`PROOF_LIST_console.md`). Skipped inside them: 9 tests.
- **To-do edit**, tried on main, behind the documents set, and before it. `scripts/todo_landing_check.py` passes each time. Items 26's and 4's edits, one after the other, still run behind it.
- **The documents set's to-do edit behind the console's: it does not fail, at no anchor.** But it puts "being built, not landed" about the console in front of the LANDED notes (top line, section 0, rows B111, B112, B118). `docs_behind/todo_edit_docs2_behind.diff` changes five phrases, nothing else. Its `READY_docs2.md` says the same in one sentence; I left that.

**What the lead must know**
- If the documents set lands first, section 0 and the top line under ours keep its words "Being built" of that moment; the row notes in front say LANDED.
- Still to fill in: `--prev` and `--date`. The to-do list's sum exists only after that. A change to any file here changes `SHA256SUMS` and `landing_list.txt`.
- `docs/research/console/O2_OBSERVATION_CONTRACT_v1.md` still lacks the `live/` sentence that row B111 calls owed; the package puts it into `docs/O2_OBSERVATION_CONTRACT_v1_20261208.md` only.
- Nobody has attacked l198a's corrections; Beta reads them after the commit.

**How the checks were made**
- Fixed paths: none of the 13 files names `/home/michael/distributed_prng_analysis` or a real dataset, pointer, ledger or seal file. `/home/michael/tfm_inbox/...` stands in two receiver files' comments only; `ledger_line` and `q4_sealed_pool_grades` are a made-up field and a panel name.
- The landing check needs git history. For it, a `.git` file in the scratch tree pointed at this worktree's git folder, with a copy of the index and no writing. The stand-in hash for landings that do not exist yet was a real one, `7e81968`. The documents set's late files were not there; its mark for Beta's messages was filled with a made-up sum in a scratch copy.

**Not run:** the documents set's late step, the other test files in `PROOF_LIST_console.md`, a browser, VM101, SER8, any copy, any pipeline step. Nothing was refused or stopped for memory. Scratch `/tmp/s868a` removed. Nothing here measures hit rate.

CONSOLE LANDING SET: complete yes; applies on 53f2404 yes and behind the documents yes; paths 26 (forced 1); to-do edit in both orders yes; tests 13 of 13 files green; for the lead: fill in `--prev` and `--date`, `git add -f` the experiments file, and if the documents set lands second, apply `docs_behind/todo_edit_docs2_behind.diff` to its script first
