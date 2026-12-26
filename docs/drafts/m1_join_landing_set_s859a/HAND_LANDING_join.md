# The join: what the owner lands by hand

**Nothing: 0 paths.** Every path of `landing_paths.txt` may go through `scripts/owner_land.py --manifest`. By hand only are `agents/watcher_agent.py`, `gate12_launch.sh`, `scripts/gate12_parity_gate.py`, `miner/`, `agent_manifests/` (`scripts/owner_land.py:86-87`) and the governed files (`scripts/gate12_parity_gate.py:174-185`); none of the 29 paths is among them, also not the three that s881a added. By reading (s886a, `c6ed5ce`; the 29th, `tests/test_watcher_safety_repairs.py`, s890a).

## Before the landing (lead and finisher)

1. **Item 26 (l225a) is on main.** The join does not run without it. Item 20 part b is on main already (`53f2404`).
2. **Beta's review** (`X-M1-JOIN`, R1) is back and its text stands in the READY, the commit message and the to-do script. The request, the review and the ledger line land by their own exchange commit, before this one. Only if they do not, add the three paths named at the end of `landing_paths.txt` to this commit.
3. On a fresh tree of main: `git apply --check -v --whitespace=error-all package_join_land.diff`. It must show no shift, and the files then have the sums in `landing_paths.txt`.
4. **To-do list:** `python3 todo_edit_join.py <main's to-do list> <new file> --prev <item 26's hash> --between <hash> --date <day> --final`. It fills in item 26's hash, and it stops when a row does not read as expected. **`--between`** is the hash of the console's landing: it left "this commit" in rows B111 and B112. If the console's practice view has not landed, it is `c6ed5ce` (rows B111, B112 and B118). Leave it out only if no other row says "this commit"; the script says so if you are wrong.
5. In `READY_join_land.md`, fill in `<FINISHER: folders, or none>`. It is the only open mark of this folder.
6. The proof (`PROOF_LIST_join.md`): SER8 is done (`ijoinb`). Still to run: line 56 once more, on the package as it is now, and the five lines on VM101, named there. Fill in what is open in its last column; write `PROOF_RECORD.md` and add it to both landing lists.
7. Make `SHA256SUMS` again last, from inside the folder. The one here covers the set as delivered.

## The landing (owner)

1. No WATCHER run and no practice run may be going while the files are copied.
2. The finisher makes the manifest: first a line `message: ...` with the text of `commit_message.txt`, then for each path `<sha256>  <file>  ->  <path>  new|modify`.
3. `python3 scripts/owner_land.py --manifest <manifest> --inbox <folder>`. It prints the plan and checks every sum. It changes nothing until the owner types `land`.

## After the landing

- `python3 scripts/todo_landing_check.py` against the new commit, and Gate 22 (`tests/test_s172_phase4_coordinator.py`) on the clean commit.
- The next landing fills in this commit's hash in the to-do list's top line, in rows B129, B225, B234, B235 and in the item 6 row "Loop wiring". s859a tried item 27's script behind the earlier text of this edit; it was not tried again behind this one.
- **Nobody switches anything on with this landing.** The 300-draw practice run does, in its own workspace, with the owner's separate yes. Its first model can be made only after item 26 has landed.
