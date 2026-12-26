# M1 item 26: what the owner lands by hand

**Nothing: 0 paths.** Every path of `landing_paths.txt` may go through `scripts/owner_land.py --manifest`. By hand only are `agents/watcher_agent.py`, `gate12_launch.sh`, `scripts/gate12_parity_gate.py`, `miner/`, `agent_manifests/` (`scripts/owner_land.py:86-87`) and the governed files (`scripts/gate12_parity_gate.py:174-185`); this set has none of them. That is by reading; no agent ran a command of this page. The sentence in `READY_l160a.md`, `READY_l164a.md` and `READY_l169a.md` that `agents/watcher_agent.py` is landed by hand is out of date.

## Before the landing (lead and finisher)

1. On a fresh tree of main: `git apply --check -v --whitespace=error-all package_i26_land.diff`. It must show no shift. On `c6ed5ce` it does not, and the files then have the sums in `landing_paths.txt`. Changed by l223a: package `0770926d387c066e746b783b0931e8ff0ba805db274fcfa78de0b350c8339eac`, `agents/retrain_check.py` `40e8c6bca9e2e7ca45e191fbbaa11496dc5d052000801dcff2a7499963dab918`, `tests/test_retrain_histories.py` `a068778dac005d3525c106d4ad505a6c136a74783b37dae7e80426c2debc30c3`.
2. **To-do list.** Fill in `@DATE@` in `todo_edit.diff` (5 places). It is made on `c6ed5ce`. If another landing comes first, the diff may not apply; then run `python3 ref/make_todo_i26.py <main's to-do list> <new file> [<hash of that landing>]`, fill in `@DATE@`, and make the diff again. The script needs the hash only if that landing's top line still says "at this commit"; that landing's own row is not touched.
3. **Gemini.** Copy `exchange/to_gemini/` and `exchange/from_gemini/` to `docs/exchange/`, unchanged, and add `exchange/ledger_line_i26.txt` as the last line of `docs/exchange/GEMINI_LEDGER.md`.
4. Copy `records_gemini/` to `docs/drafts/item26_gemini_r1_20261225/`. `records/` stays in this folder. `exchange/`, `records_gemini/` and `ref/` in this folder are not landed.
5. Run the proof (`PROOF_LIST_i26.md`), write `PROOF_RECORD.md` and add it to both landing lists.
6. Make `SHA256SUMS` again last, for the landed files of this folder only. The one here covers the set as delivered.

## The landing (owner)

1. No WATCHER run may be going while the files are copied.
2. The finisher makes the manifest: first a line `message: ...`, then for each path `<sha256>  <file>  ->  <path>  new|modify`.
3. `python3 scripts/owner_land.py --manifest <manifest> --inbox <folder>`. It prints the plan and checks every sum. It changes nothing until the owner types `land`.

Message, for the finisher to complete:

`M1 item 26: a retrain that WATCHER approved is judged on 300 held-back draws against the model that is live, and the judged files go live, whole or not at all; both switches stay off (Codex cx-lv26, Claude l158a to l169a, l177a, l186a and l223a, attacks l162a and l182a, reads l166a and l225a, Gemini X-M1-ITEM26 R1 in the place of Beta; new row B235; record docs/drafts/m1_item26_landing_set_s851a)`

## After the landing

- `python3 scripts/todo_landing_check.py` against the new commit, and Gate 22 (`tests/test_s172_phase4_coordinator.py`) on the clean commit.
- The next landing fills in this commit's hash in the to-do list's top line and in rows B129, B225, B233 and B235.
- **Nobody switches anything on with this landing.** The second practice run does, in its own workspace, with the owner's separate yes.
